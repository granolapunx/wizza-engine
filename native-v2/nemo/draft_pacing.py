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


class WindowPolicy:
    '''Measure GPU calls only. Streaming backpressure must not train the controller.'''
    def __init__(self, maximum):
        self.arms=[n for n in (2,3,4,8) if n<=maximum]
        self.arm=self.arms[-1]
        self.samples={n:[] for n in self.arms}
        self.direct=[]
        self.horizon=0
        self.rounds=self.skip=self.cooldown=self.streak=0
        self.pressure=None
        self.choices={}
        self.suffix_attempts=self.suffix_hits=0
        self.last=(0,0)

    def cache(self,hits,total):
        h,n=self.last
        self.last=hits,total
        if total>n:
            miss=max(0.,min(1.,1.-(hits-h)/(total-n)))
            self.pressure=miss if self.pressure is None else self.pressure*.75+miss*.25

    def choose(self):
        if self.cooldown:self.cooldown-=1
        if self.skip:
            self.skip-=1
            return 0
        if self.horizon<=0:
            self.horizon=12
            # Probe short graphs early on low-acceptance spans. Avoid permanently
            # excluding the wide graph after a change of subject.
            unseen=[a for a in reversed(self.arms) if len(self.samples[a])<8]
            if unseen:
                self.arm=unseen[0]
            else:
                def score(a):
                    sample=self.samples[a]
                    return sum(n for n,_ in sample)/sum(t for _,t in sample)
                winner=max(self.arms,key=score)
                if score(winner)>1.03*score(self.arm):self.arm=winner
                if self.rounds%72==0:
                    self.arm=self.arms[(self.rounds//72)%len(self.arms)]
                elif len(self.direct)>=8 and score(winner)*1.08<len(self.direct)/sum(self.direct):
                    self.skip=7
                    return 0
        self.horizon-=1
        return self.arm

    def note_direct(self,seconds):
        if seconds>0:
            self.direct.append(seconds)
            del self.direct[:-24]

    def record(self,arm,accepted,seconds,suffix=False,committed=None):
        if suffix:
            self.suffix_attempts+=1
            self.suffix_hits+=accepted
            if accepted<2:self.cooldown=24
            return
        if arm not in self.samples or seconds<=0:return
        self.rounds+=1
        self.choices[arm]=self.choices.get(arm,0)+1
        # A full-width match has no extra bonus row.
        count=committed if committed is not None else 1+accepted
        self.samples[arm].append((count,seconds))
        del self.samples[arm][:-36]
        self.streak=self.streak+1 if accepted>=arm-1 and accepted>=2 else 0
        if self.streak>=3 and arm<self.arms[-1]:
            self.arm=self.arms[-1]
            self.horizon=8
            self.streak=0
        elif self.pressure is not None and self.pressure>.35 and arm>3 and len(self.samples[arm])>=6:
            if sum(n for n,_ in self.samples[arm][-6:])<=8:
                self.arm=3
                self.horizon=8
