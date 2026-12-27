"""Comfortable pace and soft gait-quality costs; no scripted joint trajectories."""
import mujoco
import numpy as np
from walking_v8 import WalkingReward as PreviousReward, arm_qualities, paired_bonus, speed_bonus
from walking_v5 import coordination_scores, coordination_bonus

PROFILE = 'natural-walking-v9'
TARGET_SPEED = 1.2


def pace_reward(vx):
    # No stationary reward; reward peaks around the requested walking pace.
    if vx <= 0:
        return float(max(vx, -1))
    moving = np.clip(vx/.25,0,1)
    return float(3*moving*np.exp(-((vx-TARGET_SPEED)/.55)**2))


def quality_cost(tilt, vertical_speed, rotation_speed, slip_speed, airborne):
    lean = .4*np.clip((max(0,tilt-10)/25)**2,0,1)
    bounce = .2*np.clip((max(0,abs(vertical_speed)-.15)/.6)**2,0,1)
    twist = .3*np.clip((max(0,rotation_speed-.5)/2)**2,0,1)
    slip = .15*np.clip((slip_speed/.3)**2,0,1)
    flight = .25*bool(airborne)
    return float(lean+bounce+twist+slip+flight)


class WalkingReward(PreviousReward):
    def quality_metrics(self):
        p=self.unwrapped;d=p.data;m=p.model
        torso_v=np.zeros(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,self.torso,torso_v,0)
        tilt=float(np.degrees(np.arccos(np.clip(d.xmat[self.torso].reshape(3,3)[2,2],-1,1))))
        slip=[]
        for c in d.contact[:d.ncon]:
            if self.floor not in (c.geom1,c.geom2):continue
            foot=c.geom2 if c.geom1==self.floor else c.geom1
            if foot not in self.feet:continue
            velocity=np.zeros(6)
            mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_GEOM,foot,velocity,0)
            # Tangential speed at the contact point, including foot rotation.
            contact_velocity=velocity[3:]+np.cross(velocity[:3],c.pos-d.geom_xpos[foot])
            slip.append(float(np.linalg.norm(contact_velocity[:2])))
        return dict(torso_tilt_deg=tilt, vertical_speed_m_s=float(abs(torso_v[5])),
                    torso_rotation_rad_s=float(np.linalg.norm(torso_v[:3])),
                    foot_slip_m_s=float(np.mean(slip)) if slip else 0.,
                    airborne_fraction=float(not self.contacts().any()))

    def step(self, action):
        obs,reward,terminated,truncated,info=super().step(action)
        metrics=self.quality_metrics()
        cost=quality_cost(metrics['torso_tilt_deg'],metrics['vertical_speed_m_s'],
                          metrics['torso_rotation_rad_s'],metrics['foot_slip_m_s'],
                          metrics['airborne_fraction'])
        if not terminated and not info.get('motion_guard'):
            reward += pace_reward(info['x_velocity'])-info['walking_forward_reward']-info['speed_bonus']-cost
        else:
            cost=0.
        info.update(metrics, gait_quality_cost=cost, target_speed_m_s=TARGET_SPEED)
        return obs,float(reward),terminated,truncated,info
