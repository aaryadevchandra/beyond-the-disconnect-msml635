"""Beyond the Disconnect: fly an episode live in FlightGear.

    .venv\\Scripts\\python.exe demo\\flightgear_bridge.py --launch                      (starts FlightGear too)
    .venv\\Scripts\\python.exe demo\\flightgear_bridge.py --controller ppo_upset --family upset --seed 3

The episode runs in the shared JSBSim environment, unchanged (same scenarios and frozen controllers as demo/server.py),
paced to real time. After every 120 Hz physics step the JSBSim state is sent to FlightGear as a native-FDM v24 UDP packet.
FlightGear runs with --fdm=null, so it only draws the aircraft; it never touches the dynamics.
The position is moved to --base-lat/--base-lon for scenery only (JSBSim itself flies at its usual 0/0 initial position),
so the physics are identical to the reported results.
"""
from __future__ import annotations

import argparse
import logging
import math
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import CONFIG, controller, describe, scenario  # noqa: E402  (also puts the repo on sys.path)

from beyond_disconnect.env import C172AttitudeEnv  # noqa: E402

log = logging.getLogger('fg_bridge')

FT_TO_M = 0.3048
PHYSICS_DT = 1 / 120
FG_NET_FDM_VERSION = 24
# FGNetFDM v24 (408 bytes, big-endian). Checked field by field against a packet from JSBSim's own FLIGHTGEAR output.
NET_FDM_FORMAT = '>II3d22fI4I36fI4fI3I9fIif10f'
FGFS_DEFAULT = Path(r'C:\Program Files\FlightGear 2024.1\bin\fgfs.exe')


class FGPacker:
    """Builds FGNetFDM packets from a JSBSim FGFDMExec, shifting the position to a scenery location."""

    def __init__(self, fdm, base_lat_deg: float, base_lon_deg: float):
        self.fdm = fdm
        self.lat0, self.lon0 = fdm['position/lat-geod-rad'], fdm['position/long-gc-rad']
        self.base_lat, self.base_lon = math.radians(base_lat_deg), math.radians(base_lon_deg)
        # JSBSim starts on the equator; rescale east-west displacement for the new latitude
        self.lon_scale = math.cos(self.lat0) / math.cos(self.base_lat)

    def _get(self, name: str, default: float = 0.0) -> float:
        try:
            v = self.fdm[name]
        except Exception:  # property missing in this model: send a neutral value
            return default
        return v if math.isfinite(v) else default

    def packet(self) -> bytes:
        g = self._get
        lat = self.base_lat + (g('position/lat-geod-rad') - self.lat0)
        lon = self.base_lon + (g('position/long-gc-rad') - self.lon0) * self.lon_scale
        head = [FG_NET_FDM_VERSION, 0, lon, lat, g('position/h-sl-ft') * FT_TO_M,
                g('position/h-agl-ft') * FT_TO_M, g('attitude/phi-rad'), g('attitude/theta-rad'), g('attitude/psi-rad'),
                g('aero/alpha-rad'), g('aero/beta-rad'),
                g('velocities/phidot-rad_sec'), g('velocities/thetadot-rad_sec'), g('velocities/psidot-rad_sec'),
                g('velocities/vc-kts'), g('velocities/h-dot-fps'),
                g('velocities/v-north-fps'), g('velocities/v-east-fps'), g('velocities/v-down-fps'),
                g('velocities/u-fps'), g('velocities/v-fps'), g('velocities/w-fps'),
                g('accelerations/a-pilot-x-ft_sec2'), g('accelerations/a-pilot-y-ft_sec2'),
                g('accelerations/a-pilot-z-ft_sec2'),
                g('systems/stall-warn-norm'), g('aero/beta-deg')]
        rpm = g('propulsion/engine/engine-rpm')
        # num, state[4], rpm[4], 8 more arrays. State stays 0 (off): with --fdm=null FlightGear's c172p fuel tanks read
        # empty, and its engine script pops up "Out of fuel!" whenever the engine is flagged running. rpm still spins the prop.
        engines = [1, 0, 0, 0, 0, rpm, 0, 0, 0] + [0.0] * 32
        tanks = [2, g('propulsion/tank[0]/contents-lbs'), g('propulsion/tank[1]/contents-lbs'), 0.0, 0.0]
        wheels = [3] + [int(g(f'gear/unit[{k}]/WOW') > 0) for k in range(3)] + [1.0] * 3 + [0.0] * 6
        misc = [int(time.time()), 0, 25000.0]
        surfaces = [g('fcs/elevator-pos-norm'), 0.0, g('fcs/flap-pos-norm'), g('fcs/flap-pos-norm'),
                    g('fcs/left-aileron-pos-norm'), g('fcs/right-aileron-pos-norm'), g('fcs/rudder-pos-norm'),
                    g('fcs/rudder-pos-norm'), 0.0, 0.0]
        return struct.pack(NET_FDM_FORMAT, *head, *engines, *tanks, *wheels, *misc, *surfaces)


class StreamingFDM:
    """Stands in for the simulator's FGFDMExec: forwards everything, and after each physics step streams the
    state to FlightGear and waits so the episode plays in real time. It reads state only, so dynamics are unchanged."""

    def __init__(self, fdm, packer: FGPacker, sock: socket.socket, addr: tuple[str, int], speed: float):
        self._fdm, self._packer, self._sock, self._addr = fdm, packer, sock, addr
        self._dt = PHYSICS_DT / speed
        self._next = time.perf_counter()

    def __getitem__(self, name):
        return self._fdm[name]

    def __setitem__(self, name, value):
        self._fdm[name] = value

    def __getattr__(self, name):
        return getattr(self._fdm, name)

    def send(self) -> None:
        self._sock.sendto(self._packer.packet(), self._addr)

    def restart_clock(self) -> None:
        self._next = time.perf_counter()

    def run(self) -> bool:
        ok = self._fdm.run()
        self.send()
        self._next += self._dt
        lag = self._next - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
        elif lag < -0.25:  # fell behind (window drag, etc.): resync instead of fast-forwarding
            self._next = time.perf_counter()
        return ok


def launch_flightgear(fgfs: Path, port: int, lat: float, lon: float, heading: float) -> subprocess.Popen:
    args = [str(fgfs), '--aircraft=c172p', '--fdm=null', f'--native-fdm=socket,in,120,127.0.0.1,{port},udp',
            f'--lat={lat}', f'--lon={lon}', '--altitude=5000', f'--heading={heading}', '--in-air', '--vc=100',
            '--timeofday=noon', '--disable-real-weather-fetch', '--disable-ai-traffic', '--httpd=5400']
    log.info('starting FlightGear: %s', ' '.join(args))
    return subprocess.Popen(args)


def hold_frame(stream: StreamingFDM, seconds: float) -> None:
    for _ in range(int(seconds / PHYSICS_DT)):
        stream.send()
        time.sleep(PHYSICS_DT)


def fly_episode(key: str, family: str, seed: int, severity: int | None, sock: socket.socket,
                addr: tuple[str, int], base: tuple[float, float], speed: float, hold_s: float) -> dict:
    sc = scenario(family, seed, severity)
    pol = controller(key)
    env = C172AttitudeEnv(action_mode=pol.action_mode, record=False, **getattr(pol, 'env_kwargs', {}))
    obs, info = env.reset(options={'scenario': sc})
    pol.reset(info)
    stream = StreamingFDM(env.sim.fdm, FGPacker(env.sim.fdm, *base), sock, addr, speed)
    env.sim.fdm = stream
    log.info('%s | %s seed %d: %s', CONFIG['controllers'][key]['label'], family, seed, describe(sc).get('start', ''))
    hold_frame(stream, hold_s)  # show the starting attitude before control begins
    stream.restart_clock()
    done, worst = False, dict(peak_g=1.0, min_g=1.0, min_cas=1e9)
    while not done:
        obs, _, te, tr, info = env.step(pol.act(obs, info))
        done = te or tr
        s, tgt = info['state'], info['target_deg']
        worst = dict(peak_g=max(worst['peak_g'], s['nz_g']), min_g=min(worst['min_g'], s['nz_g']),
                     min_cas=min(worst['min_cas'], s['cas_kt']))
        if info['decision'] % 10 == 0 or done:
            log.info('t=%5.1fs  bank %+6.1f (cmd %+5.1f)  pitch %+5.1f (cmd %+5.1f)  %5.1f kt  %4.2f g',
                     info['sim_time_s'], math.degrees(s['phi_rad']), tgt[0], math.degrees(s['theta_rad']), tgt[1],
                     s['cas_kt'], s['nz_g'])
    log.info('episode end: %s | peak %.2f g, min %.2f g, min %.1f kt (decision-rate samples)', env.sim.stop,
             worst['peak_g'], worst['min_g'], worst['min_cas'])
    hold_frame(stream, hold_s)  # hold the final state on screen
    return worst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--controller', default='ppo_res', choices=sorted(CONFIG['controllers']))
    p.add_argument('--family', default=None, help='nominal | upset | loading | turbulence (default: first one the controller supports)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--severity', type=int, default=None, help='turbulence severity 0-7')
    p.add_argument('--episodes', type=int, default=1, help='consecutive seeds to fly (0 = forever)')
    p.add_argument('--speed', type=float, default=1.0, help='playback speed (1 = real time)')
    p.add_argument('--hold', type=float, default=3.0, help='seconds to hold the first/last frame')
    p.add_argument('--port', type=int, default=5550)
    p.add_argument('--base-lat', type=float, default=37.60, help='scenery latitude (default: over San Francisco Bay)')
    p.add_argument('--base-lon', type=float, default=-122.25)
    p.add_argument('--launch', action='store_true', help='start FlightGear and wait for it to load')
    p.add_argument('--wait', type=float, default=60.0, help='seconds to wait for FlightGear after --launch')
    p.add_argument('--fgfs', type=Path, default=FGFS_DEFAULT)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    spec = CONFIG['controllers'][a.controller]
    family = a.family or spec['families'][0]
    if family not in spec['families']:
        p.error(f'{a.controller} supports {spec["families"]}, not {family}')
    if a.launch:
        launch_flightgear(a.fgfs, a.port, a.base_lat, a.base_lon, 0.0)
        log.info('waiting %.0f s for FlightGear to load scenery...', a.wait)
        time.sleep(a.wait)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    k = 0
    while a.episodes == 0 or k < a.episodes:
        fly_episode(a.controller, family, a.seed + k, a.severity, sock, ('127.0.0.1', a.port),
                    (a.base_lat, a.base_lon), a.speed, a.hold)
        k += 1


if __name__ == '__main__':
    main()
