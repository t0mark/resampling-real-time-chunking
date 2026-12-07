#!/usr/bin/env bash
# 다중 모드 과제 자산 (임시): DP 체크포인트 3개, DP 소스 (환경 코드), block_pushing 데이터
set -euo pipefail
cd "$(dirname "$0")/assets"
B=https://diffusion-policy.cs.columbia.edu/data
declare -A CKPT=(
  [block_pushing]="epoch%3D2250-test_mean_score%3D0.287.ckpt"
  [kitchen]="epoch%3D1700-test_mean_score%3D0.580.ckpt"
  [transport_ph]="epoch%3D2100-test_mean_score%3D0.955.ckpt"
)
for t in "${!CKPT[@]}"; do
  [[ -f checkpoints/$t.ckpt ]] && continue
  curl -fL --retry 3 -s -o checkpoints/$t.ckpt.part "$B/experiments/low_dim/$t/diffusion_policy_cnn/train_0/checkpoints/${CKPT[$t]}"
  mv checkpoints/$t.ckpt.part checkpoints/$t.ckpt; echo "체크포인트: $t"
done
[[ -d diffusion_policy-main ]] || (curl -fL -s https://github.com/real-stanford/diffusion_policy/archive/refs/heads/main.tar.gz | tar xz && echo "DP 소스")
[[ -f block_pushing.zip ]] || (curl -fL -s -o block_pushing.zip $B/training/block_pushing.zip && echo "block_pushing 데이터")

# kitchen: 공식 평가 초기 상태 파일만 압축 해제
if [[ ! -f kitchen/all_init_qpos.npy ]]; then
  curl -fL -s -o kitchen.zip $B/training/kitchen.zip
  unzip -q -j -o kitchen.zip '*all_init_qpos.npy' '*all_init_qvel.npy' -d kitchen && rm kitchen.zip && echo "kitchen 초기 상태"
fi
echo 완료
