"""Blind Recognition Laboratory.

Experimental audio-to-visual encoding and blinded recognition testing, built on the
RhodopSIN modulation, export and verification engine.  The package is GUI-independent;
the Qt workspace and the participant interface live in ``rhodopsin.gui``.

Design principle: the platform tests a hypothesis, it does not assume it.  Every stimulus is
verified physically, every condition has a control, the answer key stays encrypted until
responses are locked, and the analysis plan is fixed before testing.
"""

BRL_VERSION = "1.0.0"
