cd /home/user/0to100
R=/tmp/claude-0/s/332905172025/scratchpad/results
O2=$R/participation_dev_4c43a5cb
T=$(mktemp -d -p /tmp/claude-0/s/332905172025/scratchpad); mkdir -p $T/rt $T/home $T/tmp
PY="env QT_RUNTIME_ROOT=$T/rt HOME=$T/home TMPDIR=$T/tmp QT_HOST_ENV_FILE=/nonexistent OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 KITE_ACCESS_TOKEN= TELEGRAM_BOT_TOKEN= UPSTOX_ACCESS_TOKEN= python -B -W ignore"
P=research.synth_lab.participation_governor_policy
POL="--policy governor=$P:GovernorPolicy --policy governor_eligible=$P:GovernorEligible"
for f in breadth dispersion trend volatility correlation follow_through outcomes change_detection; do POL="$POL --policy without_$f=$P:Without_$f"; done
s=$(date +%s)
$PY -m research.synth_lab.participation_eval run --set development --seeds 52600,52601,52602,52603,52604 --workers 3 --out $O2 --arms baseline,cash,passive,momentum,random,always_normal,never_trade $POL > $R/job2_run.log 2>&1
echo "run exit=$? wall=$(( $(date +%s)-s ))s" | tee -a $R/job2_run.log
$PY -m research.synth_lab.participation_eval scorecard --runs $O2 --out $O2/scorecard.json > $R/job2_scorecard.log 2>&1; echo "scorecard exit=$?" | tee -a $R/job2_scorecard.log
for a in governor governor_eligible without_breadth without_dispersion without_trend without_volatility without_correlation without_follow_through without_outcomes without_change_detection; do
  $PY -m research.synth_lab.participation_eval verdict --runs $O2 --challenger $a --out $O2/dev_verdict_$a.json > $R/job2_verdict_$a.log 2>&1; echo "verdict $a exit=$?" | tee -a $R/job2_verdict_$a.log
done
for a in governor governor_eligible; do
  $PY -m research.synth_lab.participation_timing_basket --runs $O2 --arm $a --out $O2/timing_basket_$a.json > $R/job2_timing_$a.log 2>&1; echo "timing $a exit=$?" | tee -a $R/job2_timing_$a.log
done
echo "total wall=$(( $(date +%s)-s ))s"
