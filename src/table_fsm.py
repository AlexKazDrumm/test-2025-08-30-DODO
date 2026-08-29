from dataclasses import dataclass, field
from typing import List, Dict, Optional

STATE_CFG = {
    "MIN_EMPTY_TO_DIRTY": 2.0,
    "MIN_EMPLOYEE_NEAR_FOR_CLEAN": 2.0,
    "MIN_EMPTY_AFTER_CLEAN": 2.0,
}

@dataclass
class Event:
    video: str
    table_id: str
    ts: float
    type: str
    details: Dict

@dataclass
class TableState:
    table_id: str
    state: str = "FREE"
    last_seen_guests_ts: Optional[float] = None
    dirty_since: Optional[float] = None
    cleaning_since: Optional[float] = None
    events: List[Event] = field(default_factory=list)

    def push_event(self, video: str, ts: float, etype: str, **details):
        self.events.append(Event(video=video, table_id=self.table_id, ts=ts, type=etype, details=details))

    def update(self, video: str, ts: float, guest_present: bool, employee_near: bool):
        st = self.state
        if st == "FREE":
            if guest_present:
                self.state = "OCCUPIED"
                self.push_event(video, ts, "GUESTS_SIT", prev="FREE")
        elif st == "OCCUPIED":
            if guest_present:
                self.last_seen_guests_ts = ts
            else:
                if self.last_seen_guests_ts is None:
                    self.last_seen_guests_ts = ts
                if ts - self.last_seen_guests_ts >= STATE_CFG["MIN_EMPTY_TO_DIRTY"]:
                    self.state = "DIRTY"
                    self.dirty_since = ts
                    self.push_event(video, ts, "BECOME_DIRTY")
        elif st == "DIRTY":
            if guest_present:
                self.push_event(video, ts, "SAT_ON_DIRTY")
                self.state = "OCCUPIED"
                self.last_seen_guests_ts = ts
                self.dirty_since = None
            else:
                if employee_near:
                    if self.cleaning_since is None:
                        self.cleaning_since = ts
                    if ts - self.cleaning_since >= STATE_CFG["MIN_EMPLOYEE_NEAR_FOR_CLEAN"]:
                        self.state = "CLEANING"
                        self.push_event(video, ts, "CLEANING_START", since_dirty=self.dirty_since)
                else:
                    self.cleaning_since = None
        elif st == "CLEANING":
            if guest_present:
                self.push_event(video, ts, "CLEANING_INTERRUPTED")
                self.state = "OCCUPIED"
                self.last_seen_guests_ts = ts
                self.dirty_since = None
                self.cleaning_since = None
            else:
                if self.cleaning_since is None:
                    self.cleaning_since = ts
                if ts - self.cleaning_since >= STATE_CFG["MIN_EMPTY_AFTER_CLEAN"]:
                    self.push_event(video, ts, "CLEANING_DONE")
                    self.state = "FREE"
                    self.last_seen_guests_ts = None
                    self.dirty_since = None
                    self.cleaning_since = None
