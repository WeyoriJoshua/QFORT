"""Prospective constants. Do not change after accessing external outcomes."""
from qfort.v05.data import PROFILE as LEGACY, SMOKE, SCENARIOS

SOURCE = "https://www.unb.ca/cic/datasets/iotdataset-2023.html"
DOWNLOAD = "https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/"
PAPER = "https://doi.org/10.3390/s23135941"
FAMILY_COUNTS = {
    "benign": 1098195, "bruteforce": 13064, "ddos": 33984560,
    "dos": 8090738, "mirai": 2634124, "recon": 354565,
    "spoofing": 486504, "web": 24829,
}
# Publisher table 3, exact family totals; all 34 native labels required.
NATIVE = {
    "benign": ["BenignTraffic"],
    "bruteforce": ["DictionaryBruteForce"],
    "ddos": ["DDoS-"+s for s in (
        "ACK_Fragmentation", "HTTP_Flood", "ICMP_Flood", "ICMP_Fragmentation",
        "PSHACK_Flood", "RSTFINFlood", "SlowLoris", "SYN_Flood",
        "SynonymousIP_Flood", "TCP_Flood", "UDP_Flood", "UDP_Fragmentation")],
    "dos": ["DoS-"+s for s in ("HTTP_Flood", "SYN_Flood", "TCP_Flood", "UDP_Flood")],
    "mirai": ["Mirai-"+s for s in ("greeth_flood", "greip_flood", "udpplain")],
    "recon": ["Recon-"+s for s in ("HostDiscovery", "OSScan", "PingSweep", "PortScan")]
             + ["VulnerabilityScan"],
    "spoofing": ["DNS_Spoofing", "MITM-ArpSpoofing"],
    "web": ["Backdoor_Malware", "BrowserHijacking", "CommandInjection",
            "SqlInjection", "Uploading_Attack", "XSS"],
}
LABEL_MAP = {label: family for family, labels in NATIVE.items() for label in labels}
COMPACT = ("flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate",
           "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
           "ack_flag_number", "ack_count", "syn_count", "Min", "Max", "AVG", "Std")
RICH = COMPACT + ("Srate", "Drate", "ece_flag_number", "cwr_flag_number",
                  "fin_count", "urg_count", "rst_count", "HTTP", "HTTPS", "DNS",
                  "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP",
                  "ICMP", "IPv", "LLC", "Tot sum", "Tot size", "Number",
                  "Magnitue", "Radius", "Covariance", "Variance", "Weight")
VIEWS = {"rich": RICH, "compact": COMPACT}
# Distinct publisher-export layout observed before any v0.7 model outcome.
# Exact 39-column schema; IAT excluded as in the original protocol.
CLASS_NATIVE_FEATURES = (
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count",
    "syn_count", "fin_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet",
    "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv",
    "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number",
    "Variance",
)
CLASS_COMPACT = tuple("Time_To_Live" if f == "Duration" else f
                      for f in COMPACT if f != "flow_duration")
CLASS_RICH = tuple(f for f in CLASS_NATIVE_FEATURES if f != "IAT")
CLASS_VIEWS = {"rich": CLASS_RICH, "compact": CLASS_COMPACT}

# Exclude IAT in both views as a potential collection-order feature.
# A deterministic quarter of complete feature groups, before looking at labels.
HASH_MOD = 4
HASH_KEY = "qfortv07fixedkey"
HOLDOUT_SEED = 202704
PROFILE = dict(LEGACY, population_cap=4096)
MODELS = ("mlp", "periodic", "quantum", "quantum_noent")
METHODS = ("fedavg", "fedavg_uniform", "fedprox", "scaffold", "class_balanced",
           "median", "trimmed_40", "geomedian", "reference", "circular_fedavg",
           "qfort", "qfort_anchor", "qfort_adaptive")
COMPACT_MODELS = ("mlp", "quantum")
COMPACT_METHODS = ("fedavg", "fedprox", "scaffold", "qfort_adaptive")
LR_GRID = (.03, .1)
PROX_MU = .1
GATE = {"fpr": .01, "tpr": .8, "rare_recall": .5}
PRIORS = (.01, .1, .5)
