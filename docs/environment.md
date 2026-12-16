# Execution environment

Python 3.11 is the supported development interpreter. The reference runner currently uses CPU only, including the quantum simulator. A CUDA backend, GPU-vs-CPU parity checks, resource profiling, and a complete platform-specific dependency lock remain future implementation requirements. Direct dependencies are pinned in requirements files; transitive dependencies are not yet locked.

Large NF-ToN-IoT-v2 and NF-CSE-CIC-IDS2018-v2 corpora require substantial RAM because the development loader performs in-memory conflict-aware grouping before capping samples. Use the UNSW source first. The external corpus runner must gain an out-of-core group-aware backend before routine laptop execution. Do not reduce data silently or use a first-N row shortcut.
