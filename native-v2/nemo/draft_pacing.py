"""Per-request draft pacing. This policy never chooses a target token."""
class DraftPacer:
    """Back off only on measured low-yield spans and periodically retry."""
    def __init__(self):
        self.skip = self.attempts = self.agreed = self.tried = self.backoffs = 0
        self.paused = 0

    def allow(self):
        if self.skip:
            self.skip -= 1
            self.paused += 1
            return False
        return True

    def observe(self, proposed, matched):
        self.attempts += 1
        self.agreed += matched
        self.tried += proposed
        if matched >= 2:
            self.backoffs = 0
        if self.attempts < 6:
            return
        # Poor yield includes empty proposals. A conditional success rate
        # alone hides the cost of repeatedly running a rejected drafter.
        if self.agreed <= 1 or (self.agreed <= 2 and self.tried >= 6):
            self.backoffs = min(3,self.backoffs+1)
            self.skip = 2 << self.backoffs
        else:
            self.backoffs = 0
        self.attempts = self.agreed = self.tried = 0
