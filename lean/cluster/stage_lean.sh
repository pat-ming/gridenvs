# Source this. Copies the Lean toolchain and Mathlib's compiled files to node-local disk
# and exports LEAN_BIN and LEAN_PATH for leanrepair.verify.
#
# Lean memory-maps Mathlib's 4.5 GB of .olean files. Off project storage (BeeGFS) one
# `import Mathlib` took over 10 minutes; off local disk it takes seconds and the pages
# are shared between compiler processes. The copy is one sequential read of a tar file.
#
# One copy per node, shared by all of this user's jobs there (flock around the unpack).
# Remove with: cluster/stage_lean.sh --clean (run on that node).
LEAN_ROOT=/engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean
LEAN_BUNDLE=$LEAN_ROOT/verifier/lean-bundle.tar
_base=${LEAN_LOCAL_BASE:-}
if [[ -z "$_base" ]]; then
	for d in /scratch /tmp /dev/shm; do
		# need 8 GB free for a 6.4 GB bundle
		if [[ -d $d && -w $d && $(df --output=avail -k "$d" | tail -1) -gt 8000000 ]]; then _base=$d; break; fi
	done
fi
export LEAN_LOCAL=$_base/$USER-leanverify
if [[ "${1:-}" == "--clean" ]]; then rm -rf "$LEAN_LOCAL"; echo "removed $LEAN_LOCAL"; return 0 2>/dev/null || exit 0; fi
if [[ -z "$_base" ]]; then echo "stage_lean: no local disk with 8 GB free" >&2; return 1 2>/dev/null || exit 1; fi
mkdir -p "$LEAN_LOCAL" && chmod 700 "$LEAN_LOCAL"
(
	flock 9
	if [[ ! -f $LEAN_LOCAL/.complete || $LEAN_BUNDLE -nt $LEAN_LOCAL/.complete ]]; then
		echo "stage_lean: unpacking to $LEAN_LOCAL on $(hostname)"
		_t=$SECONDS
		rm -rf "$LEAN_LOCAL/toolchain" "$LEAN_LOCAL/lib"
		tar -xf "$LEAN_BUNDLE" -C "$LEAN_LOCAL" && touch "$LEAN_LOCAL/.complete"
		echo "stage_lean: done in $((SECONDS - _t)) s"
	fi
) 9>"$LEAN_LOCAL/.lock"
[[ -f $LEAN_LOCAL/.complete ]] || { echo "stage_lean: unpack failed" >&2; return 1 2>/dev/null || exit 1; }
export LEAN_BIN=$LEAN_LOCAL/toolchain/bin/lean
export LEAN_PATH=$(ls -d "$LEAN_LOCAL"/lib/* | paste -sd:)
