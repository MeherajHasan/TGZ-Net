#!/usr/bin/env bash
# Clone official baseline repos (git-ignored) and download pretrained backbone weights.
set -u
cd "$(dirname "$0")/.."
mkdir -p third_party weights
clone() { [ -d "third_party/$1" ] || git clone -q --depth 1 "https://github.com/$2.git" "third_party/$1" && echo "cloned $1 @ $(git -C third_party/$1 rev-parse --short HEAD)"; }
clone PraNet DengPingFan/PraNet
clone Polyp-PVT DengPingFan/Polyp-PVT
clone CASCADE SLDGroup/CASCADE
clone EMCAD SLDGroup/EMCAD
clone MEGANet DinhHieuHoang/MEGANet
clone CFANet taozh2017/CFANet
get() { [ -s "weights/$1" ] || curl -sL --retry 3 -o "weights/$1" "$2"; echo "$1 $(du -h weights/$1 | cut -f1)"; }
get pvt_v2_b0.pth https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b0.pth
get pvt_v2_b2.pth https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth
get res2net50_v1b_26w_4s-3cf99910.pth https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/res2net50_v1b_26w_4s-3cf99910.pth
mkdir -p weights/mit-b0
get mit-b0/pytorch_model.bin https://huggingface.co/nvidia/mit-b0/resolve/main/pytorch_model.bin
get mit-b0/config.json https://huggingface.co/nvidia/mit-b0/resolve/main/config.json
