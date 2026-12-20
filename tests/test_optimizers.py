"""CPU regressions for the optimizer algorithms, TorchTitan recipes and checkpoints."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from omegaconf import OmegaConf
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torchtitan.components.checkpoint import LR_SCHEDULER, OPTIMIZER, CheckpointManager
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.config.manager import ConfigManager

from titanprecond.common.msign import polar_express
from titanprecond.distributed import (
    DistributorConfig,
    ParameterRecord,
    ReplicatedDistributor,
    Zero1Distributor,
    create_distributor,
    local_tensor_view,
)
from titanprecond.distributed.assignment import assign_owners
from titanprecond.distributed.buffers import ParameterBuffer
from titanprecond.distributed.checkpoint import (
    copy_state_,
    encode_state,
    state_strides,
    validate_state,
)
from titanprecond.optimizers import (
    ManifoldOptimizer,
    NormalizedSGD,
    RotationOptimizer,
    SignSGDWithMomentum,
)
from titanprecond.optimizers.manifold_muon.manifold import SpectralManifold
from titanprecond.optimizers.rotation import (
    AdamInnerOptimizer,
    ARORotationProvider,
    KLShampooEmaAccumulator,
    LionInnerOptimizer,
    ShampooEmaAccumulator,
    SignSGDInnerOptimizer,
    SOAPBATHRotationProvider,
    SOAPRotationProvider,
)
from titanprecond.optimizers.rotation.matrix_alg import MATRIX_DECOMPOSITION_FUNCTIONS
from titanprecond.torchtitan_integration import (
    MacroOptimizersContainer,
    RotationCheckpointManager,
    TitanPrecondOptimizersContainer,
    config_registry,
)
from titanprecond.torchtitan_integration.container import (
    classify_params,
    resolve_optimizer_config,
)

CONFIG_DIR = Path(config_registry.__file__).parent / "configs"
NATIVE = ("muon", "macro", "muonh", "sso")
ROTATIONS = {
    "soap": SOAPRotationProvider,
    "soapbath": SOAPBATHRotationProvider,
    "aro": ARORotationProvider,
}
INNER = {
    "adam": AdamInnerOptimizer,
    "lion": LionInnerOptimizer,
    "signsgd": SignSGDInnerOptimizer,
}


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(11, 6)
        self.layers = nn.Sequential(nn.Linear(6, 8), nn.Linear(8, 6))
        self.norm = nn.LayerNorm(6)
        self.lm_head = nn.Linear(6, 11, bias=False)
        self.lm_head.weight = self.tok_embeddings.weight
        self.frozen = nn.Parameter(torch.ones(2, 2), requires_grad=False)


def config(method, **kwargs):
    return TitanPrecondOptimizersContainer.Config(
        config_path=str(CONFIG_DIR / f"{method}.yaml"), **kwargs
    )


def make_run(method, *, dtype=torch.float32, seed=123, process_group=None, **kwargs):
    torch.manual_seed(seed)
    model = TinyModel().to(dtype=dtype)
    opt = config(method, **kwargs).build(model_parts=[model], process_group=process_group)
    return model, opt


def advance(model, opt, step):
    rng = torch.Generator().manual_seed(step)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, dtype=p.dtype, generator=rng)
    opt.step()
    opt.zero_grad()


def standalone(params, provider, **kwargs):
    options = dict(
        lr=0.1,
        weight_decay=0.0,
        accumulator=ShampooEmaAccumulator(beta2=0.5),
        rotation_provider=provider,
        inner_optimizer=AdamInnerOptimizer(config=SimpleNamespace(beta1=0.9, beta2=0.95)),
    )
    return RotationOptimizer(params, **{**options, **kwargs})


def check_bases(state):
    for key in ("left_rotation", "right_rotation"):
        basis = state[key]
        torch.testing.assert_close(basis.T @ basis, torch.eye(len(basis)), atol=2e-5, rtol=0)


def exact(a, b):
    """Compare tensor layouts and values, plus non-tensor checkpoint metadata."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            exact(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b)
        for left, right in zip(a, b, strict=True):
            exact(left, right)
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, check_stride=True)
    else:
        assert a == b, (a, b)


class ContainerTests(unittest.TestCase):
    def test_reject_invalid_scalar_and_provider_overrides_before_build(self):
        for key in (
            "learning_rate",
            "weight_decay",
            "vector_weight_decay",
            "accumulator_beta2",
            "beta1",
            "beta2",
            "beta3",
            "rotation_frequency",
        ):
            for value in (math.inf, math.nan, -0.1):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    resolve_optimizer_config(config("soap", **{key: value}))
        for key in ("beta1", "beta2", "beta3", "accumulator_beta2"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolve_optimizer_config(config("soap", **{key: 1.0}))
        for method in ROTATIONS:
            for key in ("accumulator_stat_dtype", "rotation_dtype"):
                for dtype in ("torch.bfloat16", "torch.int32", "bad"):
                    with (
                        self.subTest(method=method, key=key, dtype=dtype),
                        self.assertRaises(ValueError),
                    ):
                        resolve_optimizer_config(config(method, **{key: dtype}))
        for method, overrides in [
            ("soap", dict(matrix_decomposition="polar_express")),
            ("aro", dict(rotation_decomposition="qr_streaming_eigh")),
            ("aro", dict(rotation_decomposition="polar_express")),
            ("aro", dict(matrix_decomposition="torch_qr")),
            ("soapbath", dict(residual_decomposition="unknown")),
            ("soapbath", dict(accumulator_epsilon=math.nan)),
            ("soapbath", dict(accumulator_qr_frequency=0)),
            ("soapbath", dict(accumulator_eigenvalue_init=math.inf)),
        ]:
            with (
                self.subTest(method=method, overrides=overrides),
                self.assertRaises(ValueError),
            ):
                resolve_optimizer_config(config(method, **overrides))

    def test_all_supported_solver_and_storage_choices_refresh(self):
        streaming = {"qr_streaming_eigh", "cholesky_qr_streaming_eigh"}
        stateless = {"torch_qr", "torch_eigen_polar", "torch_eigh"}
        for method, field, allowed in (
            ("soap", "matrix_decomposition", stateless | streaming),
            ("soapbath", "residual_decomposition", stateless | streaming | {"polar_express"}),
            ("aro", "rotation_decomposition", stateless),
        ):
            for solver in MATRIX_DECOMPOSITION_FUNCTIONS:
                opts = {
                    field: solver,
                    "rotation_frequency": 2,
                    "rotation_dtype": "torch.float32",
                    "accumulator_stat_dtype": "float32",
                }
                with self.subTest(method=method, solver=solver):
                    if solver not in allowed:
                        with self.assertRaises(ValueError):
                            resolve_optimizer_config(config(method, **opts))
                        continue
                    model, opt = make_run(method, **opts)
                    advance(model, opt, 1)
                    advance(model, opt, 2)
                    matrix = opt.optimizers[0]
                    self.assertEqual(matrix.basis_execution_stats()["refresh_tensors"], 2)
                    for p, state in matrix.state.items():
                        check_bases(state)
                        self.assertTrue(torch.isfinite(p).all())
                    p = nn.Parameter(torch.randn(5, 3, dtype=torch.bfloat16))
                    provider = ROTATIONS[method](
                        config=SimpleNamespace(frequency=2, **{field: solver})
                    )
                    inner = AdamInnerOptimizer(
                        config=SimpleNamespace(
                            beta1=0.9, beta2=0.95, state_dtype=torch.bfloat16
                        )
                    )
                    direct = standalone([p], provider, inner_optimizer=inner)
                    for _ in range(2):
                        p.grad = torch.randn_like(p)
                        direct.step()
                    check_bases(direct.state[p])
                    self.assertTrue(torch.isfinite(p).all())

    def test_model_architectures_and_tied_embeddings(self):
        for name, count in [
            ("llama3_192m_soap", 192_203_520),
            ("qwen3_240m_macro", 239_392_512),
        ]:
            with self.subTest(name=name), torch.device("meta"):
                cfg = getattr(config_registry, name)()
                model = cfg.model_spec.model.build()
                self.assertEqual(len(model.layers), 12)
                self.assertEqual(model.tok_embeddings.weight.shape, (151936, 768))
                self.assertIs(model.tok_embeddings.weight, model.lm_head.weight)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                matrices = {n: p.shape for n, p, k in classify_params(model) if k == "matrix"}
                self.assertEqual(len(matrices), 84)
                self.assertTrue(all(n.startswith("layers.") for n in matrices))
                if name.startswith("llama3"):
                    layer = cfg.model_spec.model.layers[0]
                    self.assertEqual(
                        (layer.attention.n_heads, layer.attention.n_kv_heads), (12, 4)
                    )
                    self.assertEqual(matrices["layers.0.feed_forward.w1.weight"], (2048, 768))

    def test_all_builders_and_checkpoint_routing(self):
        for prefix, methods in [("llama3_192m", (*NATIVE, *ROTATIONS)), ("qwen3_240m", NATIVE)]:
            for method in methods:
                with self.subTest(prefix=prefix, method=method):
                    cfg = getattr(config_registry, f"{prefix}_{method}")()
                    self.assertEqual(cfg.dataloader.dataset, "c4")
                    self.assertEqual(Path(cfg.hf_assets_path).name, "Qwen3-0.6B")
                    self.assertEqual(cfg.parallelism.data_parallel_shard_degree, 1)
                    self.assertEqual((cfg.training.steps, cfg.training.seq_len), (10, 4096))
                    manager = (
                        RotationCheckpointManager if method in ROTATIONS else CheckpointManager
                    )
                    self.assertIs(type(cfg.checkpoint), manager.Config)
                    self.assertFalse(cfg.checkpoint.last_save_model_only)
                    self.assertEqual(
                        resolve_optimizer_config(cfg.optimizer).optimizer.method, method
                    )

    def test_seven_recipes_and_tied_learning_rates(self):
        self.assertIs(MacroOptimizersContainer, TitanPrecondOptimizersContainer)
        self.assertEqual({p.stem for p in CONFIG_DIR.glob("*.yaml")}, {*NATIVE, *ROTATIONS})
        for method in (*NATIVE, *ROTATIONS):
            with self.subTest(method=method):
                model, opt = make_run(method, learning_rate=0.004)
                matrix, vector = opt.optimizers
                self.assertEqual(opt.distributor_mode, "replicated")
                if method in ROTATIONS:
                    self.assertIsInstance(matrix, RotationOptimizer)
                    self.assertIsInstance(matrix.rotation_provider, ROTATIONS[method])
                    self.assertIsInstance(vector, SignSGDWithMomentum)
                else:
                    self.assertIsInstance(
                        matrix, torch.optim.Muon if method == "muon" else ManifoldOptimizer
                    )
                    self.assertIsInstance(vector, torch.optim.AdamW)
                seen = []
                for sub in opt:
                    for group in sub.param_groups:
                        self.assertEqual(group["lr"], 0.004)
                        for n, p in zip(group["param_names"], group["params"], strict=True):
                            self.assertIs(model.get_parameter(n), p)
                            self.assertEqual(
                                sub is matrix, n.startswith("layers.") and n.endswith("weight")
                            )
                            seen.append(id(p))
                self.assertCountEqual(
                    seen, [id(p) for p in model.parameters() if p.requires_grad]
                )
                advance(model, opt, 1)
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_wrapper_names_and_cross_part_deduplication(self):
        for method in ("macro", "soap"):
            model = nn.Module()
            model._checkpoint_wrapped_module = nn.Linear(6, 4)
            opt = config(method).build(model_parts=[model, model])
            self.assertEqual(
                [g["param_names"] for o in opt for g in o.param_groups], [["weight"], ["bias"]]
            )
            with self.assertRaisesRegex(ValueError, "canonical FQN"):
                config(method).build(model_parts=[model, nn.Linear(6, 4)])

    def test_rotation_rejects_nsgd_before_process_group_setup(self):
        for method in ROTATIONS:
            for mode in ("zero1", "replicated"):
                with self.subTest(method=method, mode=mode):
                    cfg = config(method, distributor_mode=mode, vector_method="nsgd")
                    with self.assertRaisesRegex(ValueError, "vector.method.*nsgd"):
                        resolve_optimizer_config(cfg)
                    with self.assertRaisesRegex(ValueError, "vector.method.*nsgd"):
                        cfg.build(model_parts=[nn.Linear(2, 2, bias=False)])

    def test_native_rejects_zero1_and_signsgd_before_retraction(self):
        model = TinyModel()
        before = copy.deepcopy(model.state_dict())
        for method in NATIVE:
            with self.assertRaisesRegex(ValueError, "zero1"):
                config(method, distributor_mode="zero1").build(model_parts=[model])
            with self.assertRaisesRegex(ValueError, "signsgd"):
                config(method, vector_method="signsgd").build(model_parts=[model])
            exact(before, model.state_dict())

    def test_rotation_invalid_configuration(self):
        for overrides in [
            dict(inner_optimizer_method="adamw"),
            dict(distributor_mode="unknown"),
            dict(rotation_frequency=0),
            dict(rotation_frequency=1.5),
            dict(inner_optimizer_method="signsgd", beta1=0.0),
            dict(rotation_frequency_schedule="2:1"),
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                make_run("aro", **overrides)

    def test_overrides_preserve_yaml_values(self):
        recipe = resolve_optimizer_config(config("soapbath"))
        self.assertEqual(recipe.accumulator.method, "kl_shampoo_ema")
        self.assertEqual(recipe.rotation.frequency, 100)
        self.assertEqual(recipe.inner_optimizer.method, "signsgd")
        _, opt = make_run(
            "soapbath",
            accumulator_beta2=0.75,
            rotation_frequency=3,
            beta3=0.81,
            inner_optimizer_method="lion",
            vector_method="adamw",
            vector_weight_decay=0.4,
        )
        matrix, vector = opt.optimizers
        self.assertEqual(matrix.accumulator.beta2, 0.75)
        self.assertEqual(matrix.rotation_provider.frequency, 3)
        self.assertEqual(matrix.inner_optimizer.beta3, 0.81)
        self.assertEqual(vector.param_groups[0]["weight_decay"], 0.4)
        self.assertEqual(vector.param_groups[0]["betas"], (0.9, 0.95))


class AlgorithmTests(unittest.TestCase):
    def test_soapbath_identity_cancellation_keeps_updating(self):
        p = nn.Parameter(torch.zeros(2, 2))
        opt = standalone([p], SOAPBATHRotationProvider(config=SimpleNamespace(frequency=2)))
        for step in range(1, 5):
            before = p.detach().clone()
            p.grad = torch.eye(2)
            opt.step()
            check_bases(opt.state[p])
            torch.testing.assert_close(p, before - 0.1 * torch.eye(2))
            torch.testing.assert_close(
                opt.state[p]["inner_state"]["exp_avg"], (1 - 0.9**step) * torch.eye(2)
            )

    def test_soapbath_rejects_invalid_pair_without_transport(self):
        p = nn.Parameter(torch.zeros(2, 2))
        provider = SOAPBATHRotationProvider(config=SimpleNamespace(frequency=2))
        opt = standalone([p], provider)
        p.grad = torch.tensor([[1.0, 2.0], [0.0, 3.0]])
        opt.step()
        state = opt.state[p]
        before = copy.deepcopy(state)
        for invalid in (torch.zeros(2, 2), torch.ones(2, 2), torch.full((2, 2), math.nan)):
            with patch.object(
                provider, "residual_decomposition_fn", side_effect=[-torch.eye(2), invalid]
            ) as solver:
                provider.rotation_update(state, step=2)
                self.assertEqual(solver.call_count, 2)
                exact(state, before)

    def test_cholesky_refresh_handles_singular_and_regular_statistics(self):
        for grad in (
            torch.zeros(2, 2),
            torch.tensor([[1.0, 2.0], [2.0, 4.0]]),
            torch.tensor([[3.0, 1.0], [1.0, 2.0]]),
        ):
            with self.subTest(grad=grad):
                p = nn.Parameter(torch.zeros_like(grad))
                opt = standalone(
                    [p],
                    SOAPRotationProvider(
                        config=SimpleNamespace(
                            frequency=2, matrix_decomposition="cholesky_qr_streaming_eigh"
                        )
                    ),
                )
                for _ in range(2):
                    p.grad = grad
                    opt.step()
                check_bases(opt.state[p])
                self.assertTrue(torch.isfinite(p).all())
                if not grad.count_nonzero():
                    exact(p, torch.zeros_like(grad))
                else:
                    self.assertTrue(p.count_nonzero())

    def test_cholesky_success_flag_alone_cannot_accept_a_bad_basis(self):
        model, opt = make_run(
            "soap", rotation_frequency=2, matrix_decomposition="cholesky_qr_streaming_eigh"
        )
        advance(model, opt, 1)
        with patch(
            "torch.linalg.solve_triangular", side_effect=lambda r, y, **kw: torch.zeros_like(y)
        ) as solve:
            advance(model, opt, 2)
        self.assertGreater(solve.call_count, 0)
        for state in opt.optimizers[0].state.values():
            check_bases(state)

    def test_standalone_rejects_invalid_optimizer_inputs(self):
        p = nn.Parameter(torch.eye(2))
        provider = SOAPRotationProvider(config=SimpleNamespace(frequency=2))
        for bad in (math.nan, math.inf, -0.1):
            for key in ("lr", "weight_decay"):
                with self.assertRaises(ValueError):
                    standalone([p], provider, **{key: bad})
                with self.assertRaises(ValueError):
                    standalone([{"params": [p], key: bad}], provider)
            with self.assertRaises(ValueError):
                ShampooEmaAccumulator(beta2=bad)
            with self.assertRaises(ValueError):
                AdamInnerOptimizer(config=SimpleNamespace(beta1=0.9, beta2=0.95, epsilon=bad))
            with self.assertRaises(ValueError):
                LionInnerOptimizer(config=SimpleNamespace(beta1=0.9, beta3=bad))
            with self.assertRaises(ValueError):
                SignSGDInnerOptimizer(config=SimpleNamespace(beta1=bad))
        with self.assertRaises(ValueError):
            ShampooEmaAccumulator(beta2=0.9, stat_dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            AdamInnerOptimizer(
                config=SimpleNamespace(beta1=0.9, beta2=0.95, state_dtype=torch.int32)
            )
        for cls in ROTATIONS.values():
            for bad in (0, True, 2.5, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    cls(config=SimpleNamespace(frequency=bad))
            with self.assertRaises(ValueError):
                cls(config=SimpleNamespace(frequency=2, rotation_dtype=torch.bfloat16))
        for cls in (SOAPBATHRotationProvider, ARORotationProvider):
            with self.assertRaisesRegex(ValueError, "beta1"):
                standalone(
                    [p],
                    cls(config=SimpleNamespace(frequency=2)),
                    inner_optimizer=SignSGDInnerOptimizer(config=SimpleNamespace(beta1=0.0)),
                )

    def test_explicit_standalone_names_protect_equal_shape_moments(self):
        a, b = nn.Parameter(torch.eye(2)), nn.Parameter(torch.eye(2))
        provider = SOAPRotationProvider(config=SimpleNamespace(frequency=2))
        names = {a: "A", b: "B"}
        opt = standalone([a, b], provider, parameter_names=names)
        a.grad, b.grad = torch.eye(2), -torch.eye(2)
        opt.step()
        saved = copy.deepcopy(opt.state_dict())
        self.assertEqual(saved["param_groups"][0]["param_names"], ["A", "B"])
        restored = standalone([a, b], provider, parameter_names=names)
        restored.load_state_dict(saved)
        for p, sign in ((a, 1), (b, -1)):
            exact(restored.state[p]["inner_state"]["exp_avg"], sign * 0.1 * torch.eye(2))
        reversed_opt = standalone([b, a], provider, parameter_names=names)
        before = copy.deepcopy(reversed_opt.state_dict())
        with self.assertRaisesRegex(ValueError, "names/order"):
            reversed_opt.load_state_dict(saved)
        self.assertEqual(reversed_opt.state, {b: {}, a: {}})
        exact(before, reversed_opt.state_dict())
        del saved["param_groups"][0]["param_names"]
        with self.assertRaisesRegex(ValueError, "names/order"):
            reversed_opt.load_state_dict(saved)

    def test_rotation_methods_and_inner_rules(self):
        for method in ROTATIONS:
            for inner, cls in INNER.items():
                with self.subTest(method=method, inner=inner):
                    model, opt = make_run(
                        method, inner_optimizer_method=inner, rotation_frequency=2
                    )
                    matrix = opt.optimizers[0]
                    self.assertIsInstance(matrix.inner_optimizer, cls)
                    p = model.layers[0].weight
                    start = p.detach().clone()
                    grad = torch.linspace(-1, 1, p.numel()).reshape_as(p)
                    p.grad = grad.clone()
                    opt.step()
                    direction = (
                        grad / (grad.abs() + 1e-8) if inner == "adam" else 0.2 * grad.sign()
                    )
                    torch.testing.assert_close(p, start * (1 - 3e-5) - 3e-4 * direction)
                    for step in range(2, 5):
                        advance(model, opt, step)
                        state = matrix.state[p]
                        self.assertEqual(state["step"], step)
                        self.assertTrue(torch.isfinite(p).all())
                        for key in ("left_rotation", "right_rotation"):
                            basis = state[key]
                            torch.testing.assert_close(
                                basis.T @ basis, torch.eye(len(basis)), atol=2e-5, rtol=0
                            )
                    self.assertEqual(matrix.basis_execution_stats()["refresh_tensors"], 1)

    def test_standalone_soap_statistics_and_schedule(self):
        p = nn.Parameter(torch.zeros(2, 3))
        opt = RotationOptimizer(
            [p],
            lr=0.1,
            weight_decay=0.0,
            accumulator=ShampooEmaAccumulator(beta2=0.5),
            rotation_provider=SOAPRotationProvider(
                config=SimpleNamespace(frequency=2, frequency_schedule="1:2,5:3")
            ),
            inner_optimizer=AdamInnerOptimizer(config=SimpleNamespace(beta1=0.9, beta2=0.95)),
        )
        g = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        p.grad = g
        opt.step()
        exact(opt.state[p]["left_stat"], 0.5 * (g @ g.T))
        exact(opt.state[p]["right_stat"], 0.5 * (g.T @ g))
        refresh = opt.rotation_provider.should_update_rotation
        self.assertEqual([i for i in range(1, 10) if refresh(i)], [2, 4, 5, 8])

    def test_lion_and_signsgd_momentum(self):
        for cls in (LionInnerOptimizer, SignSGDInnerOptimizer):
            inner = cls(config=SimpleNamespace(beta1=0.5, beta3=0.75, nesterov=True))
            state = {}
            inner.initialize(torch.zeros(2, 2), state)
            m = torch.zeros(2, 2)
            for step, value in enumerate([1.0, -0.2, -1.0], 1):
                g = torch.full_like(m, value)
                if cls is LionInnerOptimizer:
                    direction = 0.75 * m + 0.25 * g
                    m = 0.5 * m + 0.5 * g
                else:
                    m = 0.5 * m + g
                    direction = g + 0.5 * m
                exact(inner.update(g, state, step=step), 0.2 * direction.sign())
                exact(state["inner_state"]["exp_avg"], m)

    def test_soapbath_zero_first_gradient(self):
        model, opt = make_run("soapbath", rotation_frequency=2)
        p = model.layers[0].weight
        p.grad = torch.zeros_like(p)
        opt.step()
        advance(model, opt, 2)
        state = opt.optimizers[0].state[p]
        exact(state["left_rotation"], torch.eye(8))
        self.assertTrue(torch.isfinite(p).all())

    def test_normalized_sgd_rows_and_vectors(self):
        table = nn.Parameter(torch.ones(3, 2))
        bias = nn.Parameter(torch.ones(2))
        opt = NormalizedSGD(
            [table, bias], lr=0.1, momentum=0.5, weight_decay=0.2, update_scale=2
        )
        table.grad = torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.0, -2.0]])
        bias.grad = torch.tensor([3.0, 4.0])
        opt.step()
        torch.testing.assert_close(
            table, torch.tensor([[0.86, 0.82], [0.98, 0.98], [0.98, 1.18]])
        )
        torch.testing.assert_close(bias, torch.tensor([0.86, 0.82]))
        exact(opt.state[table]["momentum_buffer"], table.grad * 0.5)

    def test_muon_bfloat16_momentum_is_not_normalized_in_place(self):
        model, opt = make_run("muon", dtype=torch.bfloat16)
        p = model.layers[0].weight
        expected = torch.zeros_like(p)
        for g in (torch.ones_like(p), torch.full_like(p, 2)):
            p.grad = g
            expected.lerp_(g, 1 - 0.95)
            opt.step()
            exact(opt.optimizers[0].state[p]["momentum_buffer"], expected)

    def test_manifold_initial_radius_and_bfloat16_kahan(self):
        for method in ("macro", "muonh", "sso"):
            with self.subTest(method=method):
                model, opt = make_run(method, radius_scale=0.7, vector_method="nsgd")
                p = model.layers[0].weight
                self.assertAlmostEqual(p.norm().item(), 0.7 * math.sqrt(8), places=5)
                self.assertEqual(opt.optimizers[1].param_groups[0]["update_scale"], 0.7)
                advance(model, opt, 1)
                self.assertAlmostEqual(p.norm().item(), 0.7 * math.sqrt(8), places=5)
                model, opt = make_run(
                    method, dtype=torch.bfloat16, kahan=True, learning_rate=1e-5
                )
                advance(model, opt, 1)
                state = opt.optimizers[0].state[model.layers[0].weight]
                self.assertEqual(state["kahan_residue"].dtype, torch.bfloat16)
                self.assertGreater(state["kahan_residue"].abs().max().item(), 0)
                self.assertTrue(torch.isfinite(state["kahan_residue"]).all())

    def test_zero_gradients_give_finite_manifold_state(self):
        for method in ("muonh", "macro", "sso"):
            model, opt = make_run(method)
            p = model.layers[0].weight
            p.grad = torch.zeros_like(p)
            opt.step()
            self.assertTrue(torch.isfinite(p).all())
            self.assertEqual(opt.optimizers[0].state[p]["momentum_buffer"].count_nonzero(), 0)

    def test_zero_spectral_weights_recover_with_identity_gradients(self):
        for method in ("macro", "muonh", "sso"):
            for dtype in (torch.float32, torch.bfloat16):
                for kahan in (False, True):
                    for restore in (False, True):
                        with self.subTest(
                            method=method, dtype=dtype, kahan=kahan, restore=restore
                        ):
                            model = nn.Linear(3, 3, bias=False, dtype=dtype)
                            weight = model.weight
                            weight.detach().zero_()
                            opt = config(method, constraint_type="spec", kahan=kahan).build(
                                model_parts=[model]
                            )
                            if restore:
                                opt.load_state_dict(copy.deepcopy(opt.state_dict()))
                            matrix = opt.optimizers[0]
                            exact(weight, torch.zeros_like(weight))
                            for step in range(1, 9):
                                weight.grad = torch.eye(3, dtype=dtype)
                                opt.step()
                                state = matrix.state[weight]
                                self.assertEqual(state["step"], step)
                                self.assertGreater(state["u"].norm(), 0)
                                self.assertTrue(torch.isfinite(weight).all())
                                landed = weight.float()
                                if kahan:
                                    landed = landed + state["kahan_residue"].float()
                                # The first matrix is a multiple of the identity.
                                # Subsequent power iterations estimate a changing
                                # leading direction, so test boundedness thereafter.
                                self.assertLess(
                                    torch.linalg.matrix_norm(weight.float(), 2), 1.2
                                )
                                self.assertAlmostEqual(
                                    torch.linalg.matrix_norm(landed, 2).item(),
                                    1.0,
                                    delta=0.01 if step == 1 else 0.2,
                                )

    def test_spectral_retraction_restarts_only_failed_heads(self):
        generator = torch.Generator().manual_seed(123)
        manifold = SpectralManifold(generator=generator)
        weight = torch.stack(
            [torch.zeros(3, 3), torch.eye(3), torch.diag(torch.tensor([0.0, 4.0, 0.0]))]
        )
        state = {}
        manifold.init_state(weight, state)
        good = state["u"][1].clone()
        state["u"][2] = torch.tensor([[1.0], [0.0], [0.0]])  # Nonzero but in the null space.
        before = generator.get_state()
        scale = manifold.retraction_scale(weight, 2.0, state)
        self.assertFalse(torch.equal(before, generator.get_state()))
        torch.testing.assert_close(scale.flatten(), torch.tensor([1.0, 2.0, 0.5]))
        self.assertGreater(state["u"][2].norm(), 0)
        torch.testing.assert_close(state["u"][1], good)
        manifold.retract(weight, 2.0, state)
        exact(weight[0], torch.zeros_like(weight[0]))
        torch.testing.assert_close(
            torch.linalg.matrix_norm(weight, 2), torch.tensor([0.0, 2.0, 2.0])
        )

    def test_vector_group_options_validate_before_installation(self):
        for cls, beta in ((SignSGDWithMomentum, "beta1"), (NormalizedSGD, "momentum")):
            options = {"lr": 0.1, beta: 0.8}
            invalid = {
                "lr": [-0.1],
                beta: [-0.1, 1.0],
                "weight_decay": [-1.0],
                "update_scale": [0.0, -1.0],
                "initial_lr": [-1.0],
            }
            if cls is NormalizedSGD:
                invalid["eps"] = [0.0, -1.0]
            p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(3))
            opt = cls([p], **options)
            opt.add_param_group({"params": [q], beta: 0.7, "lr": 0.2})
            for param in (p, q):
                param.grad = torch.ones_like(param)
            opt.step()
            saved = copy.deepcopy(opt.state_dict())
            before = [p.detach().clone(), q.detach().clone()]
            other = nn.Parameter(torch.ones(1))
            for key, values in invalid.items():
                for bad in (*values, math.nan, math.inf, -math.inf):
                    with self.subTest(cls=cls, key=key, value=bad):
                        group = {"params": [other], key: bad}
                        with self.assertRaisesRegex(ValueError, key):
                            cls([group], **options)
                        with self.assertRaisesRegex(ValueError, key):
                            opt.add_param_group(group)
                        corrupt = copy.deepcopy(saved)
                        corrupt["state"][0]["momentum_buffer"].zero_()
                        corrupt["param_groups"][1][key] = bad
                        with self.assertRaisesRegex(ValueError, key):
                            opt.load_state_dict(corrupt)
                        exact(opt.state_dict(), saved)
                        exact([p, q], before)
                        exact(other, torch.ones_like(other))
            opt.load_state_dict(saved)
            exact(opt.state_dict(), saved)

    def test_rotation_group_options_validate_before_installation(self):
        p = nn.Parameter(torch.eye(3))
        provider = SOAPRotationProvider(config=SimpleNamespace(frequency=2))
        opt = standalone([p], provider)
        p.grad = torch.eye(3)
        opt.step()
        saved = copy.deepcopy(opt.state_dict())
        before = p.detach().clone()
        for key in ("lr", "weight_decay", "initial_lr"):
            for bad in (math.nan, math.inf, -0.1):
                with self.subTest(key=key, value=bad):
                    group = {"params": [nn.Parameter(torch.eye(2))], key: bad}
                    with self.assertRaises(ValueError):
                        standalone([group], provider)
                    with self.assertRaises(ValueError):
                        opt.add_param_group(group)
                    corrupt = copy.deepcopy(saved)
                    corrupt["param_groups"][0][key] = bad
                    corrupt["state"][0]["step"] = 5
                    with self.assertRaises(ValueError):
                        opt.load_state_dict(corrupt)
                    exact(opt.state_dict(), saved)
                    exact(p, before)
        with self.assertRaisesRegex(RuntimeError, "fixed"):
            opt.add_param_group({"params": [nn.Parameter(torch.eye(2))]})

    def test_kl_accumulator_rejects_empty_dimensions_before_mutation(self):
        accumulator = KLShampooEmaAccumulator(beta2=0.9)
        state = {}
        accumulator.initialize(torch.eye(3), state)
        accumulator.update(torch.eye(3), state, step=1)
        before = copy.deepcopy(state)
        for shape in ((0, 3), (3, 0)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "positive dimensions"):
                    accumulator.initialize(torch.empty(shape), state)
                exact(state, before)
                with self.assertRaisesRegex(ValueError, "positive dimensions"):
                    accumulator.update(torch.empty(shape), state, step=2)
                exact(state, before)

    def test_sign_vector_applies_unscaled_decay_and_lookahead(self):
        p = nn.Parameter(torch.tensor([1.0, 2.0]))
        opt = SignSGDWithMomentum([p], lr=0.1, beta1=0.5, weight_decay=0.3)
        expected = p.detach().clone()
        momentum = torch.zeros_like(p)
        for g in (torch.tensor([1.0, -1.0]), torch.tensor([-0.3, 0.3])):
            p.grad = g
            momentum = 0.5 * momentum + g
            expected = 0.97 * expected - 0.02 * (g + 0.5 * momentum).sign()
            opt.step()
            torch.testing.assert_close(p, expected)
            exact(opt.state[p]["momentum_buffer"], momentum)

    def test_polar_zero_head_and_nonzero_neighbor(self):
        x = torch.randn(5, 3)
        out = polar_express(torch.stack([torch.zeros_like(x), x]), 5)
        exact(out[0], torch.zeros_like(out[0]))
        torch.testing.assert_close(out[1], polar_express(x, 5))


class DistributorTests(unittest.TestCase):
    def test_replicated_dedup_and_fresh_gradients(self):
        p = nn.Parameter(torch.randn(3, 4))
        record = ParameterRecord("weight", p, 0)
        distributor = create_distributor([record, record], DistributorConfig())
        self.assertIsInstance(distributor, ReplicatedDistributor)
        self.assertEqual(distributor.owned_parameters, (record,))
        self.assertEqual(distributor.communication_buffer_bytes, 0)
        self.assertEqual(distributor.prepare_step(), ())
        for value in (1, 2):
            p.grad = torch.full_like(p, value)
            (item,) = distributor.prepare_step()
            exact(item.gradient_view, p.grad)
            self.assertEqual(item.parameter_view.data_ptr(), p.data_ptr())
        with self.assertRaisesRegex(ValueError, "different optimizer groups"):
            create_distributor([record, ParameterRecord("alias", p, 1)], DistributorConfig())

    def test_invalid_storage_and_duplicate_names(self):
        p = torch.randn(8, 8)
        for name, q in [("weight", p.clone()), ("other", p[2:])]:
            with self.assertRaises(ValueError):
                create_distributor(
                    [ParameterRecord("weight", p, 0), ParameterRecord(name, q, 0)],
                    DistributorConfig(),
                )
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            local_tensor_view(p[:1].expand_as(p))
        exact(local_tensor_view(p.T), p.T)

    def test_assignment_stable_across_input_order(self):
        records = [
            ParameterRecord(name, torch.empty(2), i % 2, state_bytes=cost)
            for i, (name, cost) in enumerate([("c", 4), ("a", 8), ("b", 4), ("d", 1)])
        ]
        owners = assign_owners(records, 2)
        self.assertEqual(owners, (1, 0, 1, 0))
        self.assertEqual(assign_owners(records[::-1], 2), owners[::-1])
        with self.assertRaises(ValueError):
            assign_owners(records, 0)
        with self.assertRaises(ValueError):
            assign_owners(
                [ParameterRecord("bad", torch.empty(1), 0, estimated_cost=math.nan)], 2
            )

    def test_aligned_per_dtype_buffers(self):
        records = tuple(
            ParameterRecord(str(i), torch.empty(3, dtype=dtype), 0)
            for i, dtype in enumerate(
                [torch.float32, torch.bfloat16, torch.float32, torch.float32]
            )
        )
        buffer = ParameterBuffer.create(
            records, (0, 1, 0, 1), dtype=torch.float32, device=torch.device("cpu"), world_size=2
        )
        self.assertEqual([slot.offset for slot in buffer.slots], [0, 16, 0])
        self.assertEqual([slot.owner for slot in buffer.slots], [0, 0, 1])
        self.assertEqual((buffer.send.numel(), buffer.receive.numel()), (32, 64))

    def test_nested_layout_and_empty_dict_roundtrip(self):
        src = {"inner": {}, "basis": torch.arange(6.0).reshape(2, 3).T, "step": 4}
        dst = {"inner": {}, "basis": torch.zeros(3, 2), "step": 0}
        encoded = encode_state(src)
        strides = state_strides(src)
        validate_state(encoded, dst, encoded=True, strides=strides)
        copy_state_(encoded, dst, encoded=True, strides=strides)
        exact(src, dst)
        for layout in ([0, 1], [-1, 3], [1, 4], None):
            with self.assertRaises(ValueError):
                validate_state(encoded, dst, encoded=True, strides={**strides, "basis": layout})
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            validate_state(src["basis"].double(), dst["basis"])
        with self.assertRaisesRegex(ValueError, "empty-dictionary"):
            validate_state({**encoded, "inner": {}}, dst, encoded=True, strides=strides)


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        rendezvous = (Path(cls.directory.name) / "store").as_uri()
        dist.init_process_group("gloo", init_method=rendezvous, world_size=1, rank=0)
        cls.addClassCleanup(dist.destroy_process_group)

    def test_cli_keeps_checkpoint_manager_and_optimizer_in_same_family(self):
        def parse(builder, recipe, *extra):
            return ConfigManager().parse_args(
                [
                    "--module",
                    config_registry.__name__,
                    "--config",
                    f"llama3_192m_{builder}",
                    "--optimizer.config_path",
                    str(CONFIG_DIR / f"{recipe}.yaml"),
                    *extra,
                ]
            )

        for mode in ("async", "async_with_pinned_mem"):
            args = (
                "--optimizer.distributor_mode",
                "zero1",
                "--checkpoint.enable",
                "--checkpoint.async_mode",
                mode,
            )
            with self.subTest(mode=mode):
                cfg = parse("macro", "soap", *args)
                self.assertIs(type(cfg.checkpoint), CheckpointManager.Config)
                with self.assertRaisesRegex(ValueError, "optimizer family"):
                    cfg.optimizer.build(model_parts=[TinyModel()])
                cfg = parse("aro", "soap", *args)
                self.assertIs(type(cfg.checkpoint), RotationCheckpointManager.Config)
                resolved = resolve_optimizer_config(cfg.optimizer)
                self.assertEqual(resolved.optimizer.method, "soap")
                opt = cfg.optimizer.build(
                    model_parts=[TinyModel()], process_group=dist.group.WORLD
                )
                self.assertIsInstance(opt.optimizers[0].distributor, Zero1Distributor)
                with self.assertRaisesRegex(ValueError, "synchronous"):
                    cfg.checkpoint.build(optimizers=opt)
        with self.assertRaisesRegex(ValueError, "optimizer family"):
            resolve_optimizer_config(parse("soap", "muon").optimizer)
        self.assertEqual(
            resolve_optimizer_config(parse("macro", "muon").optimizer).optimizer.method, "muon"
        )

    def build_manager(self, cls, model, opt, folder):
        sched = LRSchedulersContainer.Config(warmup_steps=1).build(
            optimizers=opt, training_steps=6
        )
        manager = cls.Config(
            enable=True,
            interval=3,
            folder=folder,
            keep_latest_k=0,
            last_save_model_only=False,
            initial_load_model_only=False,
        ).build(
            model_parts=[model],
            optimizers=opt,
            lr_schedulers=sched,
            dataloader=None,
            states={},
            sd_adapter=None,
        )
        self.addCleanup(manager.close)
        return sched, manager

    def test_replica_requires_metadata_before_loading_disk_payload(self):
        for bias in (False, True):
            with self.subTest(bias=bias), tempfile.TemporaryDirectory() as folder:

                def build(seed, frequency=2, *, bias=bias, damaged=False):
                    torch.manual_seed(seed)
                    model = nn.Linear(6, 8, bias=bias)
                    opt = config("aro", rotation_frequency=frequency).build(model_parts=[model])
                    path = str(Path(folder) / "damaged") if damaged else folder
                    sched, manager = self.build_manager(
                        RotationCheckpointManager, model, opt, path
                    )
                    return model, opt, sched, manager

                source, opt, sched, writer = build(123)
                for step in (1, 2, 3):
                    advance(source, opt, step)
                    sched.step()
                self.assertTrue(writer.save(3, last_step=True))
                saved = opt.state_dict()
                basis = "state.weight.left_rotation"
                self.assertEqual(saved[basis].stride(), (1, 8))
                stripped = {k: v for k, v in saved.items() if not k.endswith(".metadata")}
                self.assertEqual(len(saved) - len(stripped), 1 + int(bias))
                dcp.save(
                    {**source.state_dict(), OPTIMIZER: stripped, LR_SCHEDULER: sched},
                    checkpoint_id=Path(folder) / "damaged" / "step-3",
                )
                for frequency in (3, 2):
                    target, resumed, scheduler, reader = build(456, frequency, damaged=True)
                    advance(target, resumed, 1)
                    scheduler.step()
                    before = (
                        copy.deepcopy(target.state_dict()),
                        resumed.state_dict(),
                        scheduler.state_dict(),
                    )
                    with self.assertRaisesRegex(ValueError, "metadata"):
                        resumed.load_state_dict(stripped)
                    with self.assertRaisesRegex(dcp.CheckpointException, "metadata"):
                        reader.load(3)
                    exact(
                        (target.state_dict(), resumed.state_dict(), scheduler.state_dict()),
                        before,
                    )
                target, resumed, scheduler, reader = build(456)
                self.assertTrue(reader.load(3))
                exact(target.state_dict(), source.state_dict())
                exact(resumed.state_dict(), saved)
                exact(scheduler.state_dict(), sched.state_dict())
                self.assertEqual(
                    resumed.optimizers[0].state[target.weight]["left_rotation"].stride(), (1, 8)
                )
                advance(source, opt, 4)
                advance(target, resumed, 4)
                sched.step()
                scheduler.step()
                exact(target.state_dict(), source.state_dict())
                exact(resumed.state_dict(), opt.state_dict())
                exact(scheduler.state_dict(), sched.state_dict())

    def test_single_bias_rejects_untied_rates_before_commit(self):
        for mode in ("replicated", "zero1"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                model = nn.Linear(6, 8)
                opt = config("soap", distributor_mode=mode).build(
                    model_parts=[model], process_group=dist.group.WORLD
                )
                sched, reader = self.build_manager(
                    RotationCheckpointManager, model, opt, folder
                )
                advance(model, opt, 1)
                sched.step()
                saved = opt.state_dict()
                saved_model = copy.deepcopy(model.state_dict())
                saved_sched = sched.state_dict()
                advance(model, opt, 2)
                sched.step()
                before = copy.deepcopy(model.state_dict()), opt.state_dict(), sched.state_dict()
                for key in ("lr", "initial_lr"):
                    with self.subTest(key=key):
                        corrupt = {**saved, f"param_groups.bias.{key}": 1.0}
                        with self.assertRaisesRegex(ValueError, f"tied checkpoint {key}"):
                            opt.load_state_dict(corrupt)
                        exact(opt.state_dict(), before[1])
                        path = str(Path(folder) / key)
                        dcp.save(
                            {**saved_model, OPTIMIZER: corrupt, LR_SCHEDULER: saved_sched},
                            checkpoint_id=path,
                        )
                        with self.assertRaisesRegex(ValueError, f"tied checkpoint {key}"):
                            reader.dcp_load(
                                {**model.state_dict(), OPTIMIZER: opt, LR_SCHEDULER: sched},
                                path,
                                False,
                                False,
                            )
                        exact(
                            (model.state_dict(), opt.state_dict(), sched.state_dict()), before
                        )
                        self.assertEqual(opt.optimizers[0].state[model.weight]["step"], 2)
                        for sub, scheduler in zip(opt, sched, strict=True):
                            self.assertEqual(
                                sub.param_groups[0]["lr"], scheduler.get_last_lr()[0]
                            )
                            self.assertEqual(
                                sub.param_groups[0]["initial_lr"], scheduler.base_lrs[0]
                            )
                opt.load_state_dict(saved)
                exact(opt.state_dict(), saved)

    def test_rotation_rejects_empty_dimensions_before_state_creation(self):
        provider = SOAPBATHRotationProvider(config=SimpleNamespace(frequency=2))
        for mode in ("replicated", "zero1"):
            for shape in ((0, 3), (3, 0)):
                with self.subTest(mode=mode, shape=shape):
                    valid = nn.Parameter(torch.eye(3))
                    empty = nn.Parameter(torch.empty(shape))
                    accumulator = KLShampooEmaAccumulator(beta2=0.9)
                    options = dict(
                        distributor_config=DistributorConfig(mode=mode),
                        process_group=dist.group.WORLD,
                        accumulator=accumulator,
                    )
                    with patch.object(accumulator, "initialize") as init:
                        with self.assertRaisesRegex(ValueError, "positive dimensions"):
                            standalone([valid, empty], provider, **options)
                        init.assert_not_called()
                    opt = standalone([valid], provider, **options)
                    valid.grad = torch.eye(3)
                    opt.step()
                    before = copy.deepcopy(opt.state_dict())
                    with self.assertRaisesRegex(ValueError, "positive dimensions"):
                        opt.add_param_group({"params": [empty]})
                    exact(opt.state_dict(), before)

    def _direct_roundtrip(self, method, dtype, checkpoint_step, **options):
        def build(seed):
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(4, 6, bias=False), nn.Linear(6, 4, bias=False)).to(
                dtype
            )
            if method == "soap":
                matrix = standalone(
                    model.parameters(),
                    SOAPRotationProvider(config=SimpleNamespace(frequency=2)),
                )
            else:
                cfg = resolve_optimizer_config(config(method, **options))
                matrix = ManifoldOptimizer(
                    model.parameters(), [n for n, _ in model.named_parameters()], cfg
                )
            return model, matrix

        model, opt = build(42)
        baseline, control = build(42)
        for step in range(1, checkpoint_step + 1):
            advance(model, opt, step)
            advance(baseline, control, step)
        target, restored = build(43)
        target.load_state_dict(model.state_dict())
        rng = torch.random.get_rng_state()
        # Neither checkpoint helper may invoke step, even before the first gradient.
        with patch.object(opt, "step", side_effect=AssertionError("synthetic get step")):
            saved = copy.deepcopy(get_optimizer_state_dict(model, opt))
        with patch.object(restored, "step", side_effect=AssertionError("synthetic set step")):
            set_optimizer_state_dict(target, restored, saved)
        exact(torch.random.get_rng_state(), rng)
        for step in range(checkpoint_step, 5):
            if step > checkpoint_step:
                for run in ((baseline, control), (model, opt), (target, restored)):
                    advance(*run, step)
            for replica, matrix in ((model, opt), (target, restored)):
                exact(replica.state_dict(), baseline.state_dict())
                exact(matrix.state_dict(), control.state_dict())
                self.assertTrue(all(p.grad is None for p in replica.parameters()))
                for state in matrix.state_dict()["state"].values():
                    self.assertEqual(state["step"], step)
                if method != "soap":
                    exact(matrix._probe_rng.get_state(), control._probe_rng.get_state())

    def test_direct_pytorch_manifold_get_and_set_preserve_updates(self):
        for method in ("macro", "muonh", "sso"):
            for constraint in ("spec", "frob"):
                for dtype, kahan in ((torch.float32, False), (torch.bfloat16, True)):
                    for step in (0, 3):
                        with self.subTest(
                            method=method, constraint=constraint, dtype=dtype, step=step
                        ):
                            self._direct_roundtrip(
                                method, dtype, step, constraint_type=constraint, kahan=kahan
                            )

    def test_direct_pytorch_soap_get_and_set_preserve_refresh(self):
        for dtype in (torch.float32, torch.bfloat16):
            for step in (0, 3):
                with self.subTest(dtype=dtype, step=step):
                    self._direct_roundtrip("soap", dtype, step)

    def test_genuine_zero_rate_training_updates_moments_and_counters(self):
        for method in ("soap", "macro", "muonh", "sso"):
            with self.subTest(method=method):
                opts = (
                    dict(rotation_frequency=2)
                    if method == "soap"
                    else dict(constraint_type="spec")
                )
                model, opt = make_run(method, learning_rate=0.0, **opts)
                matrix = opt.optimizers[0]
                advance(model, matrix, 1)
                for state in matrix.state.values():
                    self.assertEqual(state["step"], 1)
                    buf = (
                        state["inner_state"]["exp_avg"]
                        if method == "soap"
                        else state["momentum_buffer"]
                    )
                    self.assertGreater(buf.abs().max(), 0)
                for p in model.parameters():
                    p.grad = torch.zeros_like(p)
                matrix.step()
                self.assertTrue(all(s["step"] == 2 for s in matrix.state.values()))

    def test_stock_manager_replays_step_four_spectral_probes(self):
        for method in ("sso", "muonh", "macro"):
            for kahan in (False, True):
                with (
                    self.subTest(method=method, kahan=kahan),
                    tempfile.TemporaryDirectory() as folder,
                ):
                    options = dict(constraint_type="spec", kahan=kahan)
                    model, opt = make_run(method, **options)
                    schedule, writer = self.build_manager(CheckpointManager, model, opt, folder)
                    for step in (1, 2, 3):
                        advance(model, opt, step)
                        schedule.step()
                    rng = opt.optimizers[0]._probe_rng.get_state()
                    self.assertTrue(writer.save(3, last_step=True))
                    target, resumed = make_run(method, seed=456, **options)
                    resumed_sched, reader = self.build_manager(
                        CheckpointManager, target, resumed, folder
                    )
                    self.assertTrue(reader.load(3))
                    exact(resumed.optimizers[0]._probe_rng.get_state(), rng)
                    exact(target.state_dict(), model.state_dict())
                    exact(resumed.state_dict(), opt.state_dict())
                    advance(model, opt, 4)
                    advance(target, resumed, 4)
                    schedule.step()
                    resumed_sched.step()
                    exact(target.state_dict(), model.state_dict())
                    exact(resumed.state_dict(), opt.state_dict())
                    self.assertEqual(resumed_sched.state_dict(), schedule.state_dict())

    def test_bfloat16_spectral_probe_survives_pytorch_state_dict(self):
        options = dict(constraint_type="spec", kahan=True, dtype=torch.bfloat16)
        source, opt = make_run("macro", **options)
        target, resumed = make_run("macro", seed=456, **options)
        for step in (1, 2, 3):
            advance(source, opt, step)
        saved = copy.deepcopy(get_optimizer_state_dict(source, opt.optimizers[0]))
        probe = saved["state"]["layers.0.weight"]["probe_rng_state"]
        self.assertEqual(probe.dtype, torch.uint8)
        self.assertEqual(probe.device.type, "cpu")
        target.load_state_dict(source.state_dict())
        set_optimizer_state_dict(target, resumed.optimizers[0], saved)
        exact(resumed.optimizers[0]._probe_rng.get_state(), probe)
        advance(source, opt.optimizers[0], 4)
        advance(target, resumed.optimizers[0], 4)
        exact(source.state_dict(), target.state_dict())
        exact(opt.optimizers[0].state_dict(), resumed.optimizers[0].state_dict())

    def test_zero1_vector_corruption_is_atomic(self):
        for method, field in (("adamw", "exp_avg"), ("signsgd", "momentum_buffer")):
            model, opt = make_run(
                "soap",
                vector_method=method,
                distributor_mode="zero1",
                process_group=dist.group.WORLD,
            )
            advance(model, opt, 1)
            saved = opt.state_dict()
            advance(model, opt, 2)
            before = opt.state_dict()
            key = f"state.norm.bias.{field}"
            lr = "param_groups.norm.bias.lr"
            invalid = [
                (key, None),
                (key, torch.zeros(1)),
                (key, saved[key].double()),
                (lr, None),
                (lr, math.inf),
                (lr, -1.0),
            ]
            if method == "adamw":
                invalid.extend(
                    [
                        ("state.norm.bias.exp_avg_sq", None),
                        ("state.norm.bias.step", None),
                        ("param_groups.norm.bias.betas", (math.nan, 0.95)),
                    ]
                )
            else:
                invalid.append(("param_groups.norm.bias.beta1", 1.0))
            for name, replacement in invalid:
                with self.subTest(method=method, name=name, value=replacement):
                    corrupt = saved.copy()
                    if replacement is None:
                        del corrupt[name]
                    else:
                        corrupt[name] = replacement
                    with self.assertRaises(ValueError):
                        opt.load_state_dict(corrupt)
                    exact(opt.state_dict(), before)
                    self.assertTrue(
                        all(s["step"] == 2 for s in opt.optimizers[0].state.values())
                    )
            opt.load_state_dict(saved)
            exact(opt.state_dict(), saved)

    def test_dcp_checks_disk_shape_and_dtype_before_copy(self):
        for mode in ("zero1", "replicated"):
            with tempfile.TemporaryDirectory() as folder:
                model, opt = make_run(
                    "soap",
                    vector_method="adamw",
                    distributor_mode=mode,
                    process_group=dist.group.WORLD,
                )
                _, manager = self.build_manager(RotationCheckpointManager, model, opt, folder)
                advance(model, opt, 1)
                saved = opt.state_dict()
                advance(model, opt, 2)
                before = opt.state_dict()
                for part in ("matrix", "vector"):
                    for fault in ("dtype", "shape"):
                        with self.subTest(mode=mode, part=part, fault=fault):
                            corrupt = copy.deepcopy(saved)
                            tree, key = corrupt, "state.norm.bias.exp_avg"
                            if part == "matrix":
                                key = "state.layers.0.weight.left_rotation"
                                if mode == "zero1":
                                    owner = corrupt["rotation_optimizer.layers.0.weight"]
                                    tree, key = (
                                        owner["state"]["layers.0.weight"],
                                        "left_rotation",
                                    )
                            tree[key] = (
                                tree[key].double() if fault == "dtype" else tree[key][:-1]
                            )
                            path = str(Path(folder) / f"{part}_{fault}")
                            dcp.save(
                                {OPTIMIZER: corrupt, "marker": torch.ones(1)},
                                checkpoint_id=path,
                            )
                            marker = torch.zeros(1)
                            with self.assertRaisesRegex(dcp.CheckpointException, "shape/dtype"):
                                manager.dcp_load(
                                    {OPTIMIZER: opt, "marker": marker}, path, False, False
                                )
                            exact(marker, torch.zeros(1))
                            exact(opt.state_dict(), before)

    def test_step_zero_native_save_load_preserves_first_update(self):
        for method in NATIVE:
            for constraint in ["frob", "spec"] if method != "muon" else [None]:
                with (
                    self.subTest(method=method, constraint=constraint),
                    tempfile.TemporaryDirectory() as path,
                ):
                    options = dict(constraint_type=constraint, kahan=method != "muon")
                    baseline, base_opt = make_run(method, **options)
                    model, opt = make_run(method, **options)
                    before = copy.deepcopy(model.state_dict())
                    dcp.save({"model": model, "opt": opt}, checkpoint_id=path)
                    restored, resumed = make_run(method, seed=789, **options)
                    dcp.load({"model": restored, "opt": resumed}, checkpoint_id=path)
                    advance(baseline, base_opt, 1)
                    for current, container in [(model, opt), (restored, resumed)]:
                        exact(current.state_dict(), before)
                        self.assertTrue(all(p.grad is None for p in current.parameters()))
                        matrix, vector = container.optimizers
                        self.assertEqual(len(vector.state), 5)
                        for state in vector.state.values():
                            self.assertEqual(state["step"].item(), 0)
                        if method != "muon":
                            for state in matrix.state.values():
                                self.assertEqual(state["step"], 0)
                                self.assertEqual(state["momentum_buffer"].count_nonzero(), 0)
                        advance(current, container, 1)
                        exact(current.state_dict(), baseline.state_dict())
                        for state in vector.state.values():
                            self.assertEqual(state["step"].item(), 1)
                        exact(container.state_dict(), base_opt.state_dict())

    def test_rotation_manager_saves_and_restores_complete_state(self):
        for method, vector in [("soap", "adamw"), ("soapbath", "signsgd"), ("aro", "adamw")]:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:

                def build(seed, method=method, vector=vector):
                    model, opt = make_run(
                        method, seed=seed, vector_method=vector, rotation_frequency=2
                    )
                    sched, manager = self.build_manager(
                        RotationCheckpointManager, model, opt, folder
                    )
                    return model, opt, sched, manager

                source, opt, sched, writer = build(123)
                for step in (1, 2, 3):
                    advance(source, opt, step)
                    sched.step()
                self.assertTrue(writer.save(3, last_step=True))
                target, resumed, resumed_sched, reader = build(456)
                self.assertTrue(reader.load(3))
                exact(target.state_dict(), source.state_dict())
                exact(resumed.state_dict(), opt.state_dict())
                self.assertEqual(resumed_sched.state_dict(), sched.state_dict())
                advance(source, opt, 4)
                advance(target, resumed, 4)
                exact(target.state_dict(), source.state_dict())
                exact(resumed.state_dict(), opt.state_dict())

    def test_replicated_snapshot_preserves_gradients_and_lazy_slots(self):
        model, opt = make_run("soap", vector_method="adamw")
        model.layers[0].weight.grad = torch.ones_like(model.layers[0].weight)
        before = copy.deepcopy(model.state_dict())
        snapshot = opt.state_dict()
        matrix, vector = opt.optimizers
        self.assertEqual(matrix.state, {layer.weight: {} for layer in model.layers})
        self.assertFalse(vector.state)
        exact(model.layers[0].weight.grad, torch.ones_like(model.layers[0].weight))
        exact(model.state_dict(), before)
        opt.step()
        self.assertEqual(snapshot["state.layers.0.weight.step"], 0)
        self.assertEqual(opt.state_dict()["state.layers.0.weight.step"], 1)
        self.assertEqual(opt.state_dict()["state.layers.1.weight.step"], 0)

    def test_replicated_corrupt_vector_rejected_before_matrix_mutation(self):
        model, opt = make_run("soap", vector_method="adamw")
        advance(model, opt, 1)
        saved = opt.state_dict()
        advance(model, opt, 2)
        before = opt.state_dict()
        saved["state.norm.bias.exp_avg"] = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            opt.load_state_dict(saved)
        exact(opt.state_dict(), before)

    def test_replicated_incompatible_frequency_rejected(self):
        _, a = make_run("soap", rotation_frequency=3)
        _, b = make_run("soap", rotation_frequency=2)
        with self.assertRaisesRegex(ValueError, "algorithm"):
            b.load_state_dict(a.state_dict())

    def test_native_rotation_rejects_reordered_names(self):
        model, opt = make_run("soap")
        advance(model, opt, 1)
        matrix = opt.optimizers[0]
        state = copy.deepcopy(matrix.state_dict())
        state["param_groups"][0]["param_names"].reverse()
        with self.assertRaisesRegex(ValueError, "names/order"):
            matrix.load_state_dict(state)

    def test_bfloat16_native_rotation_load_keeps_float32_state(self):
        model, opt = make_run("soap", dtype=torch.bfloat16, rotation_frequency=2)
        for step in (1, 2, 3):
            advance(model, opt, step)
        restored, resumed = make_run("soap", dtype=torch.bfloat16, rotation_frequency=2)
        restored.load_state_dict(model.state_dict())
        for a, b in zip(opt, resumed, strict=True):
            b.load_state_dict(a.state_dict())
        for state in resumed.optimizers[0].state.values():
            self.assertEqual(state["inner_state"]["exp_avg"].dtype, torch.float32)
            self.assertEqual(state["left_rotation"].dtype, torch.float32)
        advance(model, opt, 4)
        advance(restored, resumed, 4)
        exact(model.state_dict(), restored.state_dict())

    def test_zero1_requires_explicit_plain_tensor_group(self):
        with self.assertRaisesRegex(ValueError, "process_group"):
            make_run("soap", distributor_mode="zero1")

    def test_zero1_async_save_rejected(self):
        _, opt = make_run("aro", distributor_mode="zero1", process_group=dist.group.WORLD)
        for mode in ("async", "async_with_pinned_mem"):
            cfg = RotationCheckpointManager.Config(enable=True, async_mode=mode)
            with self.assertRaisesRegex(ValueError, "synchronous"):
                cfg.build(optimizers=opt)

    def test_zero1_rejects_ownership_layout_and_stride_changes(self):
        model, opt = make_run(
            "soapbath", distributor_mode="zero1", process_group=dist.group.WORLD
        )
        self.assertIsInstance(opt.optimizers[0].distributor, Zero1Distributor)
        advance(model, opt, 1)
        saved = opt.state_dict()
        key = next(k for k in saved if k.startswith("rotation_optimizer."))
        advance(model, opt, 2)
        before = opt.state_dict()
        for field in ("owner_ranks", "group_ranks", "layout_fingerprint"):
            corrupted = copy.deepcopy(saved)
            metadata = json.loads(corrupted[key]["metadata"])
            metadata["distributor"][field] = "mismatch"
            corrupted[key]["metadata"] = json.dumps(
                metadata, sort_keys=True, separators=(",", ":")
            )
            with self.assertRaisesRegex(ValueError, "layout, ownership"):
                opt.load_state_dict(corrupted)
            exact(opt.state_dict(), before)
        layouts = saved[key]["state_layouts"]
        name = next(iter(layouts))
        layout = json.loads(layouts[name])
        layout["left_rotation"] = [0, 0]
        layouts[name] = json.dumps(layout)
        with self.assertRaisesRegex(ValueError, "dense"):
            opt.load_state_dict(saved)
        exact(opt.state_dict(), before)

    def test_manifold_validates_name_lengths_and_qkv_split(self):
        base_cfg = SimpleNamespace(
            optimizer=SimpleNamespace(
                method="macro",
                constraint_type="frob",
                radius_scale=1.0,
                learning_rate=0.01,
                beta1=0.9,
                weight_decay=0.0,
                qkv_split=False,
            ),
            model=SimpleNamespace(n_head=None, n_kv_head=None),
        )
        p1 = nn.Parameter(torch.randn(8, 8))
        p2 = nn.Parameter(torch.randn(8, 8))
        with self.assertRaisesRegex(ValueError, "at least one parameter"):
            ManifoldOptimizer([], [], base_cfg)
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            ManifoldOptimizer([p1, p2], ["layers.0.attention.wq.weight"], base_cfg)
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            ManifoldOptimizer(
                [p1],
                ["layers.0.attention.wq.weight", "layers.0.attention.wk.weight"],
                base_cfg,
            )

        qkv_cfg = copy.deepcopy(base_cfg)
        qkv_cfg.optimizer.qkv_split = True
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ManifoldOptimizer([p1], ["layers.0.attention.wq.weight"], qkv_cfg)

        qkv_cfg.model = SimpleNamespace(n_head=12, n_kv_head=4)
        wq = nn.Parameter(torch.randn(24, 8))
        wk = nn.Parameter(torch.randn(8, 8))
        wv = nn.Parameter(torch.randn(8, 8))
        wo = nn.Parameter(torch.randn(8, 24))
        opt = ManifoldOptimizer(
            [wq, wk, wv, wo],
            [
                "layers.0.attention.wq.weight",
                "layers.0.attention.wk.weight",
                "layers.0.attention.wv.weight",
                "layers.0.attention.wo.weight",
            ],
            qkv_cfg,
        )
        self.assertEqual([g["heads"] for g in opt.param_groups], [12, 4, 4, 1])
        self.assertAlmostEqual(opt.param_groups[0]["radius"], math.sqrt(24 // 12))
        self.assertAlmostEqual(opt.param_groups[1]["radius"], math.sqrt(8 // 4))
        self.assertAlmostEqual(opt.param_groups[3]["radius"], math.sqrt(8))

        with self.assertRaisesRegex(ValueError, "not divisible"):
            ManifoldOptimizer(
                [nn.Parameter(torch.randn(10, 8))],
                ["layers.0.attention.wq.weight"],
                qkv_cfg,
            )
        with self.assertRaisesRegex(ValueError, "matched no attention"):
            ManifoldOptimizer([wo], ["layers.0.attention.wo.weight"], qkv_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "macro_qkv.yaml"
            raw = OmegaConf.load(CONFIG_DIR / "macro.yaml")
            raw.optimizer.qkv_split = True
            OmegaConf.save(raw, bad_yaml)
            with self.assertRaisesRegex(ValueError, "qkv_split=True is not supported"):
                resolve_optimizer_config(
                    TitanPrecondOptimizersContainer.Config(config_path=str(bad_yaml))
                )

    def test_sign_sgd_nesterov_group_override_and_resume(self):
        p_ref = nn.Parameter(torch.zeros(1))
        opt_ref = SignSGDWithMomentum([p_ref], lr=0.1, beta1=0.5, nesterov=False)
        for grad_val in (1.0, -0.3):
            p_ref.grad = torch.tensor([grad_val])
            opt_ref.step()
        self.assertAlmostEqual(p_ref.item(), -0.04, places=6)

        p_override = nn.Parameter(torch.zeros(1))
        opt_override = SignSGDWithMomentum(
            [{"params": [p_override], "nesterov": False}],
            lr=0.1,
            beta1=0.5,
            nesterov=True,
        )
        for grad_val in (1.0, -0.3):
            p_override.grad = torch.tensor([grad_val])
            opt_override.step()
        self.assertAlmostEqual(p_override.item(), p_ref.item(), places=7)

        with self.assertRaisesRegex(ValueError, "nesterov must be a bool"):
            SignSGDWithMomentum(
                [{"params": [nn.Parameter(torch.zeros(1))], "nesterov": 1}],
                lr=0.1,
                beta1=0.5,
            )

        p_save = nn.Parameter(torch.zeros(1))
        opt_save = SignSGDWithMomentum([p_save], lr=0.1, beta1=0.5, nesterov=False)
        p_save.grad = torch.tensor([1.0])
        opt_save.step()
        saved = copy.deepcopy(opt_save.state_dict())

        p_load = nn.Parameter(p_save.detach().clone())
        opt_load = SignSGDWithMomentum([p_load], lr=0.1, beta1=0.5, nesterov=True)
        opt_load.load_state_dict(saved)
        self.assertIs(opt_load.param_groups[0]["nesterov"], False)
        p_load.grad = torch.tensor([-0.3])
        opt_load.step()
        self.assertAlmostEqual(p_load.item(), p_ref.item(), places=7)

        with tempfile.TemporaryDirectory() as tmp:
            m1 = nn.Linear(4, 4, bias=True)
            cfg_false = Path(tmp) / "soap_non_nesterov.yaml"
            raw = OmegaConf.load(CONFIG_DIR / "soap.yaml")
            raw.vector.method = "signsgd"
            raw.vector.nesterov = False
            OmegaConf.save(raw, cfg_false)
            c_false = TitanPrecondOptimizersContainer(
                TitanPrecondOptimizersContainer.Config(config_path=str(cfg_false)),
                model_parts=[m1],
            )
            m1.weight.grad = torch.ones_like(m1.weight)
            m1.bias.grad = torch.ones_like(m1.bias)
            c_false.step()
            snap = c_false.state_dict()

            m2 = nn.Linear(4, 4, bias=True)
            c_true = TitanPrecondOptimizersContainer(
                TitanPrecondOptimizersContainer.Config(
                    config_path=str(CONFIG_DIR / "soap.yaml"),
                ),
                model_parts=[m2],
            )
            with self.assertRaisesRegex(ValueError, "Incompatible vector checkpoint nesterov"):
                c_true.load_state_dict(snap)

    def test_consistent_scheduler_total_steps_resume_keeps_rates_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_state = copy.deepcopy(nn.Linear(4, 4, bias=True).state_dict())

            def build_run(training_steps: int, dump_dir: str):
                model = nn.Linear(4, 4, bias=True)
                model.load_state_dict(copy.deepcopy(init_state))
                opt_cfg = TitanPrecondOptimizersContainer.Config(
                    config_path=str(CONFIG_DIR / "soapbath.yaml"),
                    rotation_frequency=2,
                )
                container = opt_cfg.build(model_parts=[model])
                lr_cfg = LRSchedulersContainer.Config(
                    warmup_steps=2,
                    total_steps=20,
                    decay_type="cosine",
                    min_lr_factor=0.02,
                )
                schedulers = lr_cfg.build(
                    optimizers=container, training_steps=training_steps
                )
                ckpt_cfg = RotationCheckpointManager.Config(
                    enable=True,
                    interval=10,
                    folder="checkpoint",
                    last_save_model_only=False,
                )
                ckpt = ckpt_cfg.build(
                    dataloader=None,
                    model_parts=[model],
                    optimizers=container,
                    lr_schedulers=schedulers,
                    states={},
                    sd_adapter=None,
                    base_folder=dump_dir,
                )
                return model, container, schedulers, ckpt

            # Uninterrupted 11-step reference with total_steps=20.
            m_ref, c_ref, s_ref, _ = build_run(20, str(Path(tmp) / "ref"))
            grads = [
                (
                    torch.sin(torch.arange(16, dtype=torch.float32).reshape(4, 4) + step),
                    torch.cos(torch.arange(4, dtype=torch.float32) + step),
                )
                for step in range(1, 12)
            ]
            for gw, gb in grads:
                m_ref.weight.grad = gw.clone()
                m_ref.bias.grad = gb.clone()
                c_ref.step()
                s_ref.step()

            # Stop at step 10 with total_steps=20, save, then resume to step 20.
            run_dir = str(Path(tmp) / "resumed")
            m1, c1, s1, ckpt1 = build_run(10, run_dir)
            for step in range(10):
                gw, gb = grads[step]
                m1.weight.grad = gw.clone()
                m1.bias.grad = gb.clone()
                c1.step()
                s1.step()
            ckpt1.save(10, last_step=True)

            m2, c2, s2, ckpt2 = build_run(20, run_dir)
            self.assertTrue(ckpt2.load(10))
            opt_lrs = [g["lr"] for opt in c2.optimizers for g in opt.param_groups]
            sched_lrs = [s.get_last_lr()[0] for s in s2.schedulers]
            for opt_lr, sched_lr in zip(opt_lrs, sched_lrs, strict=True):
                self.assertAlmostEqual(opt_lr, sched_lr, places=12)

            gw, gb = grads[10]
            m2.weight.grad = gw.clone()
            m2.bias.grad = gb.clone()
            c2.step()
            s2.step()
            self.assertTrue(torch.equal(m2.weight, m_ref.weight))
            self.assertTrue(torch.equal(m2.bias, m_ref.bias))


if __name__ == "__main__":
    unittest.main()
