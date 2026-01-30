from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
from shapely.geometry import Polygon, Point, box
import time
import json
import numpy as np

@dataclass
class TrackState:
    track_id: int
    centroid: Tuple[float, float]
    bbox: Tuple[float, float, float, float] # x1, y1, x2, y2
    velocity: Tuple[float, float] = (0.0, 0.0)
    is_inside: bool = False
    enter_frame: int = -1
    last_seen_frame: int = -1
    timestamp: float = 0.0
    confidence: float = 0.0

@dataclass
class TailgatingEvent:
    gate_id: str
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    master_id: int
    follower_ids: List[int] = field(default_factory=list)
    event_type: str = "tailgating_unauthorized"
    confidence: float = 0.0

    def to_dict(self):
        return {
            "gate_id": self.gate_id,
            "start_time": round(self.start_time, 2),
            "end_time": round(self.end_time, 2),
            "frame_range": [self.start_frame, self.end_frame],
            "track_ids": [self.master_id] + self.follower_ids,
            "event_type": self.event_type,
            "confidence": self.confidence
        }

class GateFSM:
    # States
    STATE_IDLE = "IDLE"
    STATE_FIRST_PERSON_ENTER = "FIRST_PERSON_ENTER"
    STATE_WAITING_FOR_EXIT = "WAITING_FOR_EXIT"
    STATE_TAILGATING_DETECTED = "TAILGATING_DETECTED"
    STATE_RESET = "RESET"

    def __init__(self, gate_id: str, polygon_coords: List[Tuple[float, float]], 
                 tailgating_time_threshold: float = 1.5,
                 reset_cooldown: float = 2.0,
                 max_event_duration: float = 30.0):
        self.gate_id = gate_id
        self.region = Polygon(polygon_coords)
        # For stricter exit, we might want to use the same region or slightly larger
        # But for "completely inside", we use region.contains(box)
        self.exit_region = self.region.buffer(10) # 10 pixels buffer
        
        self.tailgating_time_threshold = tailgating_time_threshold
        self.reset_cooldown = reset_cooldown
        self.max_event_duration = max_event_duration
        
        self.state = self.STATE_IDLE
        self.master_id: Optional[int] = None
        self.master_enter_time: float = 0.0
        self.last_activity_time: float = 0.0
        self.current_timestamp: float = 0.0
        
        self.processed_followers: Set[int] = set() 
        self.current_event: Optional[TailgatingEvent] = None
        self.completed_events: List[dict] = []
        
        # Persistent state for each track
        self.track_states: Dict[int, TrackState] = {}
        self.current_occupants: Set[int] = set()

    def update(self, current_tracks: List[TrackState], frame_id: int, timestamp: float):
        """
        Args:
            current_tracks: List of TrackState (partial) from current frame
        """
        self.current_timestamp = timestamp
        
        # 1. Update Track States (Velocity, Inside/Outside)
        active_track_ids = set()
        inside_ids = set()
        
        for obs in current_tracks:
            tid = obs.track_id
            active_track_ids.add(tid)
            
            # Get or create persistent state
            if tid not in self.track_states:
                self.track_states[tid] = TrackState(
                    track_id=tid,
                    centroid=obs.centroid,
                    bbox=obs.bbox,
                    velocity=(0.0, 0.0),
                    is_inside=False,
                    enter_frame=-1,
                    last_seen_frame=frame_id,
                    timestamp=timestamp,
                    confidence=obs.confidence
                )
            
            state = self.track_states[tid]
            
            # Calculate Velocity
            dt = timestamp - state.timestamp
            if dt > 0:
                vx = (obs.centroid[0] - state.centroid[0]) / dt
                vy = (obs.centroid[1] - state.centroid[1]) / dt
                state.velocity = (vx, vy)
            
            # Update Position & Time
            state.centroid = obs.centroid
            state.bbox = obs.bbox
            state.last_seen_frame = frame_id
            state.timestamp = timestamp
            
            # Check Region Status (STRICT CONTAINMENT)
            # Must be completely inside the polygon
            track_box = box(*state.bbox) # x1, y1, x2, y2
            
            if not state.is_inside:
                # Entering? (Strict: box completely inside region)
                if self.region.contains(track_box):
                    state.is_inside = True
                    state.enter_frame = frame_id
            else:
                # Exiting? (Strict: box no longer completely inside region)
                # Note: user asked for "completely inside counts as tailgating".
                # If they step out partially, are they "out"?
                # Let's assume once inside, they stay "inside" until they leave exit_region (hysteresis)
                # OR, strictly follow "completely inside" for status.
                # Given the user's emphasis, let's make is_inside strict.
                if not self.region.contains(track_box):
                    state.is_inside = False
            
            if state.is_inside:
                inside_ids.add(tid)

        self.current_occupants = inside_ids

        # Cleanup old tracks (optional, to save memory)
        # self._cleanup_stale_tracks(frame_id)
        
        # 2. State Machine Transitions
        
        if self.state == self.STATE_IDLE:
            if len(inside_ids) > 0:
                # Find the one who entered earliest among current occupants
                # or just pick one if simultaneous
                candidates = [self.track_states[tid] for tid in inside_ids]
                candidates.sort(key=lambda x: x.enter_frame)
                
                master = candidates[0]
                self.master_id = master.track_id
                self.master_enter_time = timestamp
                self.state = self.STATE_WAITING_FOR_EXIT
                self.last_activity_time = timestamp
                self.processed_followers = set()
                
                self.current_event = TailgatingEvent(
                    gate_id=self.gate_id,
                    start_time=timestamp,
                    end_time=timestamp,
                    start_frame=frame_id,
                    end_frame=frame_id,
                    master_id=self.master_id,
                    confidence=master.confidence
                )
                print(f"[{self.gate_id}] State: IDLE -> WAITING_FOR_EXIT (Master: {self.master_id})")

        elif self.state in [self.STATE_WAITING_FOR_EXIT, self.STATE_TAILGATING_DETECTED]:
            # First, check if in TAILGATING_DETECTED and all participants are still inside
            if self.state == self.STATE_TAILGATING_DETECTED:
                all_participants = {self.master_id} | set(self.current_event.follower_ids) if self.current_event else set()
                if not all(pid in inside_ids for pid in all_participants):
                    self._reset_state()
                    # After reset, state is IDLE, so skip further processing
                    return
            
            # Check for tailgaters
            # Condition: Both Master AND Follower must be completely inside
            if self.master_id in inside_ids:
                for tid in inside_ids:
                    if tid != self.master_id and tid not in self.processed_followers:
                        # Potential tailgater
                        # Strict check: Master is inside (checked above) AND Follower is inside (tid in inside_ids)
                        self.state = self.STATE_TAILGATING_DETECTED
                        self.processed_followers.add(tid)
                        if self.current_event:
                            self.current_event.follower_ids.append(tid)
                            self.current_event.end_time = timestamp
                            self.current_event.end_frame = frame_id
                        
                        print(f"[{self.gate_id}] TAILGATING DETECTED! Master: {self.master_id}, Follower: {tid} (Both completely inside)")
            else:
                # Master is NOT completely inside anymore.
                # We do NOT detect new tailgaters in this frame, even if someone else is inside.
                pass

            # Update event end time if there is activity (anyone inside)
            if len(inside_ids) > 0:
                self.last_activity_time = timestamp
                if self.current_event:
                    self.current_event.end_time = timestamp
                    self.current_event.end_frame = frame_id
            
            # Reset Condition
            # 1. Normal reset: empty for > cooldown
            if len(inside_ids) == 0:
                if (timestamp - self.last_activity_time) > self.reset_cooldown:
                    self._reset_state()
            
            # 2. Force reset: Max duration exceeded
            if (timestamp - self.master_enter_time) > self.max_event_duration:
                 print(f"[{self.gate_id}] Force Reset: Max duration exceeded")
                 self._reset_state()

    def _reset_state(self):
        self._finish_event()
        self.state = self.STATE_IDLE
        self.master_id = None
        print(f"[{self.gate_id}] State: -> IDLE (Reset)")

    def _finish_event(self):
        if self.current_event:
            if len(self.current_event.follower_ids) > 0:
                self.completed_events.append(self.current_event.to_dict())
            self.current_event = None

    def get_events(self) -> List[dict]:
        events = self.completed_events
        self.completed_events = []
        return events

    def get_debug_info(self):
        return {
            "state": self.state,
            "inside_count": len(self.current_occupants),
            "inside_ids": list(self.current_occupants),
            "master": self.master_id,
            "last_activity": self.last_activity_time,
            "cooldown_timer": self.current_timestamp - self.last_activity_time
        }
