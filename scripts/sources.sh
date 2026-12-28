#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$W/downloads"
while read -r slug commit digest; do
  name=${slug#*/}
  case "$slug" in
    hughmadden/*) dest="$W/$name";;
    *) dest="$W/flashinfer/3rdparty/$name";;
  esac
  patchfile="$R/patches/$name.patch"
  stamp="$digest"
  if [[ -f $patchfile ]]; then stamp+=" $(sha256sum < "$patchfile")"; fi
  if [[ -f "$dest/.recipe-source" ]]; then
    [[ $(cat "$dest/.recipe-source") == "$stamp" ]] || { echo "Changed inputs. Choose a fresh work directory." >&2; exit 1; }
    continue
  fi
  file="$W/downloads/$name.tar.gz"
  if [[ ! -f $file ]]; then
    curl -fL --retry 4 "https://codeload.github.com/$slug/tar.gz/$commit" -o "$file.part"
    mv "$file.part" "$file"
  fi
  echo "$digest  $file" | sha256sum -c -
  stage=$(mktemp -d "$W/source.XXXXXXXX")
  tar -xzf "$file" --no-same-owner --strip-components=1 -C "$stage"
  if [[ -f $patchfile ]]; then patch --batch -d "$stage" --fuzz=0 -p1 < "$patchfile"; fi
  printf '%s\n' "$stamp" > "$stage/.recipe-source"
  if [[ -e $dest ]]; then rmdir "$dest"; fi
  mv -T "$stage" "$dest"
done < "$R/sources.lock"
