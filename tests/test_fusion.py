import pytest
from pydantic import ValidationError

from nomos.orchestrator.state import Signals
from nomos.scoring.fusion import PROVISIONAL_WEIGHTS, fuse


def test_p_comun_ignora_s2():  # P1.26: (0.5·1 + 0.2·0) / 0.7
    assert fuse(Signals(s1=1.0, s2=0.5, s3=0.0), (0.5, 0.3, 0.2)) == pytest.approx(0.5 / 0.7)


def test_pesos_provisionales_promedian():
    assert fuse(Signals(s1=0.9, s2=0.6, s3=0.3), PROVISIONAL_WEIGHTS) == pytest.approx(0.6)


@pytest.mark.parametrize("weights", [(0.5, 0.5), (0.6, 0.3, 0.3), (1.2, -0.1, -0.1)])
def test_rechaza_pesos_invalidos(weights):
    with pytest.raises(ValueError):
        fuse(Signals(s1=1, s2=1, s3=1), weights)


def test_senales_fuera_de_rango_se_rechazan():
    with pytest.raises(ValidationError):
        Signals(s1=1.2, s2=0.5, s3=0.5)
