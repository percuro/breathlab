#!/usr/bin/env bash
# Install breathlab on this Linux computer from its source folder (dev log R10).
#
#   scripts/install_linux.sh              install or update (window and PDF reports)
#   scripts/install_linux.sh --deep       also PyTorch for the CNN (about 1 GB more)
#   scripts/install_linux.sh --uninstall  remove the program and its menu entry
#
# The program gets its own environment (uv tool) with the package versions of uv.lock,
# the commands `breathlab` and `breathlab-app` in ~/.local/bin and an entry in the
# application menu. The data home (~/data/breathlab) is never touched.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
share="${XDG_DATA_HOME:-$HOME/.local/share}"
desktop_file="$share/applications/breathlab.desktop"
icon_file="$share/icons/hicolor/scalable/apps/breathlab.svg"
build_info="$here/src/breathlab/BUILD_INFO.json"

extras=(app pdf)
action=install
for arg in "$@"; do
    case "$arg" in
        --deep) extras+=(deep) ;;
        --uninstall) action=uninstall ;;
        -h | --help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
done

if ! command -v uv >/dev/null 2>&1; then
    echo "breathlab is installed with uv: sudo pacman -S uv (or https://docs.astral.sh/uv/)" >&2
    exit 1
fi

refresh_menu() {
    command -v update-desktop-database >/dev/null 2>&1 \
        && update-desktop-database -q "$share/applications" 2>/dev/null || true
    command -v gtk-update-icon-cache >/dev/null 2>&1 \
        && gtk-update-icon-cache -q -t "$share/icons/hicolor" 2>/dev/null || true
}

if [[ "$action" == uninstall ]]; then
    uv tool uninstall breathlab 2>/dev/null || echo "the program was not installed"
    rm -f "$desktop_file" "$icon_file"
    refresh_menu
    echo "breathlab removed; your data in ~/data/breathlab are kept"
    exit 0
fi

cd "$here"
commit="$(git rev-parse HEAD)"
branch="$(git rev-parse --abbrev-ref HEAD)"
dirty=false
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    dirty=true
    echo "note: the source folder has uncommitted changes; they are installed too, and"
    echo "      every run records the commit as 'dirty'"
fi

work="$(mktemp -d)"
trap 'rm -rf "$work" "$build_info"' EXIT
# the commit this copy is built from: a run records it in its manifest (runs._git_info)
printf '{"commit": "%s", "dirty": %s, "branch": "%s", "built": "%s"}\n' \
    "$commit" "$dirty" "$branch" "$(date -Iseconds)" >"$build_info"

# the package versions of uv.lock: the installed program computes with what was tested
extra_flags=()
for extra in "${extras[@]}"; do extra_flags+=(--extra "$extra"); done
uv export --frozen --no-dev --no-emit-project --no-header --no-hashes \
    "${extra_flags[@]}" -o "$work/constraints.txt" -q
index_flags=()
if [[ " ${extras[*]} " == *" deep "* ]]; then
    # PyTorch without CUDA from its own index, as in pyproject.toml ([tool.uv.sources])
    index_flags=(--index "https://download.pytorch.org/whl/cpu" --index-strategy unsafe-best-match)
fi

spec="breathlab[$(IFS=,; echo "${extras[*]}")] @ file://$here"
echo "installing breathlab ($branch, ${commit:0:8}) with: ${extras[*]}"
uv tool install --force --reinstall-package breathlab --python "$(cat .python-version)" \
    --constraints "$work/constraints.txt" "${index_flags[@]}" "$spec"

bin_dir="$(uv tool dir --bin)"
mkdir -p "$(dirname "$desktop_file")" "$(dirname "$icon_file")"
cp packaging/breathlab.svg "$icon_file"
cat >"$desktop_file" <<EOF
[Desktop Entry]
Type=Application
Name=breathlab
GenericName=Breath analysis
Comment=Analysis of exhaled-breath data (eNose, MS, GC-MS, GC-IMS)
Exec=$bin_dir/breathlab-app
Icon=breathlab
Terminal=false
Categories=Science;MedicalSoftware;
Keywords=breath;eNose;mass spectrometry;breathomics;
EOF
refresh_menu

"$bin_dir/breathlab" --version
echo
echo "Done. Start breathlab from the application menu, or:"
echo "  breathlab-app     its own window"
echo "  breathlab ui      in the browser"
case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) echo "($bin_dir is not on your PATH: uv tool update-shell, then open a new terminal)" ;;
esac
