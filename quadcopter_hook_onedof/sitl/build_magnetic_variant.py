"""Build only a private magnetic-lookup replacement; never rebuild PX4/plugins.

The original magnetometer .o is copied verbatim. ECL's exact lookup source,
tables, header and math helpers are copied into a standalone compilation unit.
Only the three legacy lookup functions are adapted to the caller's units.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(output, px4):
    output, px4 = Path(output).resolve(), Path(px4).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    original = px4 / 'build/px4_sitl_default/build_gazebo'
    evidence = {}
    copies = {
        px4/'src/lib/ecl/geo_lookup/geo_mag_declination.cpp': source/'geo_mag_declination.cpp',
        px4/'src/lib/ecl/geo_lookup/geo_mag_declination.h': source/'geo_mag_declination.h',
        px4/'src/lib/ecl/geo_lookup/geo_magnetic_tables.hpp': source/'geo_magnetic_tables.hpp',
        px4/'src/lib/mathlib/math/Limits.hpp': source/'Limits.hpp',
        original/'CMakeFiles/gazebo_magnetometer_plugin.dir/src/gazebo_magnetometer_plugin.cpp.o': output/'original_magnetometer.o',
        original/'CMakeFiles/gazebo_magnetometer_plugin.dir/src/geo_mag_declination.cpp.o': output/'original_lookup.o',
    }
    for src, dst in copies.items():
        shutil.copy2(src, dst)
        evidence[str(src)] = dict(copy=str(dst), sha256=sha(src))
    (source/'mathlib').mkdir()
    (source/'mathlib/mathlib.h').write_text('#include "../Limits.hpp"\n')
    (source/'legacy_units.cpp').write_text('''#include "geo_mag_declination.h"
// Legacy caller: degrees for angles; 0.01 * strength is Gauss.
float get_mag_declination(float lat, float lon) { return get_mag_declination_degrees(lat, lon); }
float get_mag_inclination(float lat, float lon) { return get_mag_inclination_degrees(lat, lon); }
float get_mag_strength(float lat, float lon) { return get_mag_strength_gauss(lat, lon) * 100.f; }
''')
    (source/'probe.cpp').write_text('''#include <cstdio>
float get_mag_declination(float,float); float get_mag_inclination(float,float); float get_mag_strength(float,float);
int main() { float lat=47.397742f,lon=8.545594f;
printf("{\\"declination_deg\\":%.10g,\\"inclination_deg\\":%.10g,\\"strength_gauss\\":%.10g}\\n",
get_mag_declination(lat,lon), get_mag_inclination(lat,lon), .01f*get_mag_strength(lat,lon)); }
''')
    commands = []
    def run(args):
        commands.append(args)
        with (output/'build.log').open('a') as log:
            subprocess.run(args, cwd=str(output), check=True, stdout=log, stderr=subprocess.STDOUT)
    objects = []
    for name in ['geo_mag_declination', 'legacy_units']:
        obj = output/(name+'.o')
        run(['/usr/bin/c++', '-std=c++14', '-fPIC', '-O2', '-g', '-DNDEBUG', '-I'+str(source), '-c', str(source/(name+'.cpp')), '-o', str(obj)])
        objects.append(str(obj))
    ninja = subprocess.check_output(['ninja', '-C', str(original), '-t', 'commands', 'gazebo_magnetometer_plugin'], text=True)
    (output/'original_ninja_commands.txt').write_text(ninja)
    link = next(shlex.split(line) for line in ninja.splitlines() if '-shared' in shlex.split(line) and 'libgazebo_magnetometer_plugin.so' in shlex.split(line))
    assert link[:2] == [':', '&&'] and link[-2:] == ['&&', ':']
    link = link[2:-2]
    libdir = output/'lib'
    libdir.mkdir()
    library = libdir/'libgazebo_magnetometer_plugin.so'
    converted = []
    for arg in link:
        if arg.endswith('/gazebo_magnetometer_plugin.cpp.o'):
            converted.append(str(output/'original_magnetometer.o'))
        elif arg.endswith('/geo_mag_declination.cpp.o'):
            converted.extend(objects)
        elif arg == 'libgazebo_magnetometer_plugin.so':
            converted.append(str(library))
        elif arg.endswith('.so') and not arg.startswith('-') and not Path(arg).is_absolute():
            converted.append(str(original/arg))
        else:
            converted.append(arg)
    run(converted)
    static = {}
    for label, obs in [('legacy', [str(original/library.name), '-Wl,-rpath,'+str(original)]), ('matched', objects)]:
        probe = output/('probe_'+label)
        run(['/usr/bin/c++', str(source/'probe.cpp'), *obs, '-o', str(probe)])
        static[label] = json.loads(subprocess.check_output([str(probe)], text=True))
    manifest = dict(library=str(library), library_sha256=sha(library), original_library=str(original/library.name),
        original_library_sha256=sha(original/library.name), copied_inputs=evidence, static_values=static,
        generated_sources={str(p):sha(p) for p in source.rglob('*') if p.is_file()},
        commands=commands, original_sensor_object_reused_verbatim=True,
        unchanged='PX4, iris/world SDF, GPS/IMU/magnetic noise, all timing/control code; only magnetic reference lookup changed')
    (output/'build_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(manifest=str(output/'build_manifest.json'), static=static), indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--px4', type=Path, default=Path('/home/sx/PX4-Autopilot'))
    a=p.parse_args()
    build(a.output, a.px4)
