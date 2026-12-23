#!/usr/bin/env bash
# The engine's toolchain environment: oneAPI 2026.2 with its own oneDNN (scripts/install-deps.sh installs both). Source
# it, do not run it:
#   source scripts/oneapi-env.sh
# XEN_ONEAPI=DIR picks another oneAPI (default /opt/intel/oneapi/2026.2): its last path part names the version, as in
# /opt/intel/oneapi/2025.3. XEN_DNNL_ROOT=DIR another oneDNN install (unset = oneAPI's). Its lib dir goes FIRST in
# LD_LIBRARY_PATH: the binaries' RUNPATH yields to it, and oneapi-vars.sh puts oneAPI's libdnnl.so.3 (same soname)
# there. Changing it: delete build/CMakeCache.txt and rebuild.
# Only that version is set up: a newer oneAPI beside it is never picked instead (the engine is built and tested
# with this one). When it is not there, sourcing fails with what is missing.
case $- in *u*) _xen_nounset=1; set +u ;; *) _xen_nounset=0 ;; esac  # oneapi-vars.sh reads unset variables
_xen_oneapi=${XEN_ONEAPI:-/opt/intel/oneapi/2026.2}
_xen_version=${_xen_oneapi##*/}
_xen_compiler=/opt/intel/oneapi/compiler/$_xen_version
_xen_dnnl=${XEN_DNNL_ROOT:-}
_xen_want=""  # the CMPLR_ROOT the chosen setup gives: the check that it took
if [ -f "$_xen_oneapi/oneapi-vars.sh" ]; then
  . "$_xen_oneapi/oneapi-vars.sh" --force >/dev/null 2>&1
  _xen_want=$_xen_oneapi
elif [ -f /opt/intel/oneapi/setvars.sh ] && [ -d "$_xen_compiler" ]; then
  # Component layout without the versioned umbrella dir: apt packages alone (the Docker image), or an upgrade that
  # rebuilt the umbrella without its oneapi-vars.sh. setvars.sh alone takes each component's newest version, so the
  # compiler is pinned by its config file (which setvars.sh rewrites in place: a file of our own).
  _xen_config=$(mktemp)
  echo "compiler=$_xen_version" > "$_xen_config"
  . /opt/intel/oneapi/setvars.sh --force --config="$_xen_config" >/dev/null 2>&1
  rm -f "$_xen_config"
  _xen_want=$_xen_compiler
fi
_xen_failed=0
if [ -z "$_xen_want" ]; then
  echo "oneapi-env: no oneAPI $_xen_version: neither $_xen_oneapi/oneapi-vars.sh nor $_xen_compiler exists;" \
    "scripts/install-deps.sh installs it, or XEN_ONEAPI=DIR names another" >&2
  _xen_failed=1
elif [ "${CMPLR_ROOT:-}" != "$_xen_want" ]; then
  echo "oneapi-env: oneAPI $_xen_version wanted, but its setup left the compiler at '${CMPLR_ROOT:-}' (expected" \
    "$_xen_want); reinstall oneAPI $_xen_version (scripts/install-deps.sh)" >&2
  _xen_failed=1
fi
if [ "$_xen_failed" = 0 ] && [ -n "$_xen_dnnl" ] && [ -f "$_xen_dnnl/lib/libdnnl.so" ]; then
  export DNNLROOT=$_xen_dnnl
  export LD_LIBRARY_PATH=$_xen_dnnl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export CPATH=$_xen_dnnl/include${CPATH:+:$CPATH}
fi
[ "$_xen_nounset" = 1 ] && set -u
_xen_status=$_xen_failed
unset _xen_oneapi _xen_version _xen_compiler _xen_dnnl _xen_want _xen_config _xen_failed _xen_nounset
if [ "$_xen_status" != 0 ]; then
  unset _xen_status
  return 1
fi
unset _xen_status
