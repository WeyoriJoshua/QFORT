"""Protocol constants finalized before accessing any NF-BoT-IoT-v2 records."""
from qfort.v05.data import PROFILE as LEGACY_PROFILE, SMOKE, SCENARIOS
from .aggregation import METHODS, TRIM_FRACTION, GEOMEDIAN_EPS, GEOMEDIAN_STEPS

DATASET = "nf_bot_v2"
PROFILE_NAME = "out_of_development_acquisition"
HOLDOUT_SEED = 202703
SMOKE_HOLDOUT_SEED = 202702
PUBLISHED_COUNTS = {
    "benign": 135037,
    "ddos": 18331847,
    "dos": 16673183,
    "reconnaissance": 2620999,
    "theft": 2431,
}
PROFILE = dict(LEGACY_PROFILE, population_cap=4096)
MODELS = ("mlp", "periodic", "quantum", "quantum_noent")
OPERATIONAL_GATE = {"fpr": .01, "tpr": .80, "rare_recall": .50}
PRIOR_STRESS = (.01, .10, .50)
PROTOCOL = {
    "id": "qfort-v06-bot-frozen-20261219",
    "methods": list(METHODS), "models": list(MODELS), "scenarios": list(SCENARIOS),
    "trim_fraction_per_tail": TRIM_FRACTION,
    "geomedian_steps": GEOMEDIAN_STEPS, "geomedian_eps": GEOMEDIAN_EPS,
    "operational_gate": OPERATIONAL_GATE,
    "attack_prior_sensitivity": list(PRIOR_STRESS),
    "interpretation": "Descriptive confirmation on one unseen acquisition corpus; simulated clients and shared holdout.",
}


def validate_store(store, source):
    """Validate official class accounting as well as source dataset identity."""
    if source["dataset"] != DATASET or store.audit["class_rows"] != PUBLISHED_COUNTS:
        raise ValueError("NF-BoT-IoT-v2 published class counts do not match")
    if store.audit["rows"] != sum(PUBLISHED_COUNTS.values()):
        raise ValueError("NF-BoT-IoT-v2 population mismatch")
