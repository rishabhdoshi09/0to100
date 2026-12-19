"""Native adaptive intelligence for the EXPLORATION lane. No external model: linear algebra and statistics only.

The adaptive ranker re-orders exploration candidates from what settled outcomes have taught it. It never
raises position size, never labels anything VALIDATED and never touches a frozen prospective lane. A
non-adaptive benchmark (the fixed exploration rule) is scored on the same inputs every session.
"""
