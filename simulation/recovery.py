"""First-crossing and sustained recovery with explicit right-censoring."""
from __future__ import annotations
import numpy as np

class RecoveryTracker:
    def __init__(self,threshold=0.75,sustained_window=5):
        self.threshold=float(threshold); self.sustained_window=int(sustained_window)
        self.transition_count=0; self.events=[]; self._active=None
    def start(self,step):
        if self._active is not None: self.events.append(self._finish(censored=True))
        self.transition_count+=1
        self._active={"start_step":int(step),"first_crossing_steps":None,"sustained_recovery_steps":None,
                      "sustained_start_steps":None,"consecutive_above":0,"censored_first":False,"censored_sustained":False}
    def _finish(self,censored):
        e=dict(self._active)
        if censored:
            e["censored_first"]=e["first_crossing_steps"] is None
            e["censored_sustained"]=e["sustained_recovery_steps"] is None
        return e
    def observe(self,step,accuracy):
        if self._active is None: return
        elapsed=int(step)-self._active["start_step"]
        if accuracy>=self.threshold:
            if self._active["first_crossing_steps"] is None: self._active["first_crossing_steps"]=elapsed
            self._active["consecutive_above"]+=1
            if self._active["consecutive_above"]>=self.sustained_window and self._active["sustained_recovery_steps"] is None:
                self._active["sustained_recovery_steps"]=elapsed
                self._active["sustained_start_steps"]=elapsed-self.sustained_window+1
                self.events.append(self._finish(censored=False)); self._active=None
        else: self._active["consecutive_above"]=0
    def summary(self,final=False):
        events=list(self.events)
        if self._active is not None: events.append(self._finish(censored=True))
        def stats(key,censored_key):
            vals=[e[key] for e in events if e[key] is not None]
            return {"recovered_count":len(vals),"censored_count":sum(e[censored_key] for e in events),
              "recovery_rate":len(vals)/self.transition_count if self.transition_count else None,
              "mean_steps_conditional":float(np.mean(vals)) if vals else None,
              "median_steps_conditional":float(np.median(vals)) if vals else None,
              "values":vals}
        first=stats("first_crossing_steps","censored_first"); sustained=stats("sustained_recovery_steps","censored_sustained")
        return {"threshold":self.threshold,"sustained_window":self.sustained_window,"transition_count":self.transition_count,
          "pending":self._active is not None,"first_crossing":first,"sustained":sustained,"events":events}
