# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
# /etc/profile.d/kw-nn.sh (the kw layer, every distro): Python finds the
# layer's kwnn module (/usr/lib/kw/python/kwnn.py: WebNN on the guest's
# neural network accelerator, .agents/nn.md) without being told. Debian's
# Python finds it anyway (the layer links it into /usr/lib/python3/
# dist-packages); this is for the others, and for virtual environments.
# The module has no accelerator in a browser without WebNN, and says so.
# Shell builtins only: every shell start reads this.

case ":${PYTHONPATH:-}:" in
*:/usr/lib/kw/python:*) ;;
*) export PYTHONPATH="/usr/lib/kw/python${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
