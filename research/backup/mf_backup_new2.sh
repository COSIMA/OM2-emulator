#!/bin/bash
# Back up the files changed since the 14 Dec 2026 upload: batches_<name>.txt lines "reldir<TAB>files..." (relative to OM2-emulator).
# Checksum checked per file; identical assets are left alone; nothing deleted anywhere (no --sync-delete-assets).
cd /scratch/pawsey0364/txs156/OM2-emulator
MF=/software/projects/pawsey0364/txs156/unimelb-mf-clients-0.8.8/bin/unix/unimelb-mf-upload
P=/projects/proj-6700_oceanensembles-1128.4.1306/tsohail/OM2-emulator
LOGS=native/logs/mf/new_$(date +%m%d)
mkdir -p $LOGS
one() {   # one batch line
    d=${1%%$'\t'*}; files=${1#*$'\t'}; tag=$(echo "$d" | tr / _)_$RANDOM
    for try in 1 2 3 4; do        # parallel batches can race to create the same new folder on Mediaflux: try again
        if $MF --mf.config $HOME/.Arcitecta/mflux.cfg --dest "$P/$d" --create-parents --csum-check --nb-workers 4 --split --nb-retries 5 --quiet $files > $LOGS/$tag.log 2>&1 \
           && grep -qE "Failed files: +0" $LOGS/$tag.log; then echo "$(date +%T) OK $d ($(echo $files | wc -w) files)"; return; fi
        sleep $((RANDOM % 20 + 5))
    done
    echo "$(date +%T) FAIL $d -> $LOGS/$tag.log"
}
export -f one; export MF P LOGS
for name in first pools; do echo "$(date +%T) == $name"; tr '\n' '\0' < research/backup/batches_$name.txt | xargs -0 -P ${PAR:-6} -I{} bash -c 'one "$@"' _ {}; done
until grep -q DONE native/logs/migrate_ugrid.log; do sleep 60; done
echo "$(date +%T) == ugrid"; tr '\n' '\0' < research/backup/batches_ugrid.txt | xargs -0 -P ${PAR:-6} -I{} bash -c 'one "$@"' _ {}
echo "$(date +%T) DONE"
