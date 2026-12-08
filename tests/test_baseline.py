import mpmath as mp
import numpy as np
import pytest
from src.assemblages import assemblage, direct_trace, mub_effects
from src.finite_sdp import solve_finite


def test_mub_gram_and_partial_trace():
    groups = mub_effects()
    for x, group in enumerate(groups):
        assert np.linalg.norm(group.sum(axis=0)-np.eye(3)) < 2e-15
        gram = np.einsum("aij,bji->ab", group, group)
        assert np.max(np.abs(gram-np.eye(3))) < 2e-15
        for other in groups[:x]:
            assert np.max(np.abs(np.einsum("aij,bji->ab",group,other)-1/3)) < 2e-15
        for v in (0., 5/12, 1.):
            states = [assemblage(m,v) for m in group]
            assert np.linalg.norm(sum(states)-np.eye(3)/3) < 1e-15
            for m,s in zip(group,states):
                assert np.linalg.norm(direct_trace(m,v)-s) < 2e-15
                assert np.linalg.eigvalsh(s).min() > -1e-15
    assert np.linalg.norm(groups[1,1].T-groups[1,1]) > 1


def test_81_strategy_primal_dual():
    result = solve_finite(mub_effects())
    with mp.workdps(70):
        reference = (1+3*mp.sqrt(5))/16
        assert abs(result["primal_value"]-reference) < 1e-7
        assert abs(result["dual_value"]-reference) < 1e-7
    assert result["strategies"] == 81 and result["status"] == "Solved"
    assert result["gap"] < 1e-7
    assert max(result["primal_residual"],result["dual_residual"],result["marginal_max_frobenius"]) < 1e-7
    assert result["min_hidden_eigenvalue"] > -1e-8


def test_memory_guard_precedes_enumeration():
    with pytest.raises(ValueError,match="budget"):
        solve_finite([mub_effects()[0]]*20)

