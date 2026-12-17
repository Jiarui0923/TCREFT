#!/usr/bin/env bash
# Clone the external prediction models into models/ (paths match config.yaml).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models

clone() { [ -d "models/$2" ] || git clone --depth 1 "$1" "models/$2"; }

clone https://github.com/GfellerLab/MixTCRpred            MixTCRpred
clone https://github.com/mnielLab/NetTCR-2.2              NetTCR2.2
clone https://github.com/barthelemymp/TULIP-TCR          TULIP
clone https://github.com/Jiarui0923/QCAI                 QCAI
clone https://github.com/Tulane-Mettu-Landry-Lab/tcr-sr  tcr-srim
clone https://github.com/ElanaPearl/InterPLM             InterPLM

echo "done. models/: $(ls models)"
