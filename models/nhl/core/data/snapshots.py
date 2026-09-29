"""Point-in-time queries (Phases 2-3).

Every query that feeds a prediction goes through here with an `as_of` timestamp and sees
only rows known strictly before it (CLAUDE.md rule 1).
"""
