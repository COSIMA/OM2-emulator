#!/bin/bash
# stage1.sh FIRST LAST: the holder's staging (64 reads in flight), one node, years FIRST..LAST + the weather file
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native; ICE=/scratch/pawsey0364/txs156/OM2-emulator/ice; WEATHER=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt
stage() {
    BYTES=$(stat -c %s $1); BLOCKS=$(( (BYTES + 67108863) / 67108864 )); PER=$(( (BLOCKS + 7) / 8 ))
    if [ "$(stat -c %s $2 2>/dev/null || echo 0)" != $BYTES ]; then
        for i in $(seq 0 7); do dd if=$1 of=$2 bs=64M skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc,sparse status=none & done; wait
    fi
    echo "$(date +%T) $(basename $2)"
}
export -f stage
mkdir -p /tmp/om2-emulator /tmp/om2-native /tmp/om2-joint /tmp/miopen
T0=$(date +%s)
list() { for y in $(seq $1 $2); do echo $NATIVE/train_$y.pt /tmp/om2-native/train_$y.pt
    echo $ICE/joint3_$y.pt /tmp/om2-joint/joint3_$y.pt; echo $ICE/atm_$y.pt /tmp/om2-joint/atm_$y.pt; done; }
{ echo $WEATHER /tmp/om2-emulator/coupler_weather_all_v1.pt; list $1 $2; } | xargs -P 8 -n 2 bash -c 'stage $0 $1'
sync; touch /tmp/om2-joint/STAGED_TRAIN; echo "$(hostname) years $1-$2 staged in $(( $(date +%s) - T0 )) s"
