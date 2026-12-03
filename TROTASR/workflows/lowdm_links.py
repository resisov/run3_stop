"""Recount the low-dM CR-to-SR background links from registered intermediate MC only."""
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from TROTASR.utils.io import read_json, write_json
from TROTASR.utils.paths import ERAS, ROOT, internal_path
from TROTASR.utils.lowdm_control_links import REVISION

DIRECTORY = ROOT / 'stats/run3/lowdm_control_links'
PHASES = (('nominal', None, 'nominal', 48), ('jme', 'cms_trota_jme', 'all_weights', 24),
          ('nonjme', 'nominal_friend_nonjme', 'nominal', 24))


def phase_workers(phase, default, common, nominal):
    return (nominal if phase == 'nominal' and nominal is not None else common) or default


def controller_args(args):
    args = list(args)
    if not args or not Path(os.fsdecode(args.pop(0))).name.startswith('python'):
        return False
    if args[:1] == [b'-u']:
        args.pop(0)
    if args[:3] != [b'-m', b'TROTASR', b'lowdm-links']:
        return False
    args=args[3:]
    while args:
        flag=args.pop(0)
        n={b'--workers':1,b'--nominal-workers':1,b'--adopt-nominal':2,b'--recover-jme':2,
           b'--adopt-nonjme':2}.get(flag)
        if n is None or len(args)<n or not all(i.isdigit() for i in args[:n]):
            return False
        del args[:n]
    return True


def adopted_slots(retained):
    # Called AFTER ps sampled external slots. Only old, still live, account-owned
    # orphans of this exact inventory can already be booked in both counts.
    from TROTASR.workflows.resources import process_identity
    n=0
    for i,row in retained.rows.items():
        rec=process_identity(row['pid'])
        if not rec or rec['start_ticks'] != row['ticks']: continue
        args=rec['arguments']
        if ('--inventory' in args and args[args.index('--inventory')+1] == str(retained.inventory)
                and '--task-index' in args and args[args.index('--task-index')+1] == str(i)):
            n+=1
    return n


def prepare():
    from TROTASR.workflows.validation_regions import inventory, _background_inventory
    inputs = _background_inventory(inventory())
    rows = []
    for era in ERAS:
        for raw in inputs[era]:
            path = Path(raw['input'])
            if (path.parent != Path('inputs')/era or not re.fullmatch(r'mc_shard_\d+\.root', path.name)
                    or not internal_path(ROOT/path).is_file()
                    or not internal_path(ROOT/'inputs/friends/trota_nominal'/era/path.name).is_file()):
                raise ValueError('Missing registered intermediate or nominal friend: '+str(path))
            rows.append(dict(input=str(path), year=era, entries=int(raw['entries'])))
    for phase, shape, weights, _ in PHASES:
        path = DIRECTORY/(phase+'.json')
        opts = dict(modes=['lowdm'], variations=[weights], chunk_size=8192,
                    use_trota_friend=True, fixed_lowdm_membership=True, lhe_weights=False)
        if shape:
            opts['shape_mode'] = shape
        tasks = [dict(t, output=str((DIRECTORY/phase/t['year']/(Path(t['input']).stem+'.json.gz')).relative_to(ROOT)))
                 for t in rows]
        plan = dict(schema=REVISION, phase=phase, tasks=tasks, histogram_options=opts)
        if path.exists():
            if read_json(path) != plan:
                raise ValueError('Existing low-dM inventory differs: '+str(path))
        else:
            write_json(path, plan)
    return rows


def finished(path, plan):
    state_path = path.with_suffix('.state.json')
    if not state_path.is_file():
        return False
    state = read_json(state_path)
    tasks = plan['tasks']
    return (state.get('status') == 'complete' and state.get('failed') == 0
            and state.get('complete') == state.get('total') == len(tasks)
            and all((r := state['results'].get(t['input'], {})).get('status') == 'complete'
                    and r.get('output') == t['output'] and (ROOT/t['output']).is_file() for t in tasks))


def take_workers(pid, ticks, inventory, plan):
    """Transfer our previous dispatcher's live file workers, not its process group."""
    import signal
    from TROTASR.workflows.histogram_resources import RetainedJMEWorkers
    proc = Path('/proc')/str(pid)
    def fields(p):
        return (p/'stat').read_text().rsplit(') ',1)[1].split()
    def argv(p):
        return (p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    def owner():
        args = argv(proc)
        return (proc.stat().st_uid == os.getuid() and int(fields(proc)[19]) == ticks
                and controller_args(args)
                and (proc/'cwd').resolve() == ROOT.parent)
    state = read_json(inventory.with_suffix('.state.json'))
    inode = (DIRECTORY/'controller.lock').stat().st_ino
    def owns_lock():
        return any(len(f)>5 and f[1]=='FLOCK' and f[3]=='WRITE' and f[4]==str(pid)
                   and f[5].split(':')[-1]==str(inode)
                   for f in (s.split() for s in Path('/proc/locks').read_text().splitlines()))
    if state.get('status') != 'running' or state.get('pid') != pid or not owner() or not owns_lock():
        raise RuntimeError('No matching live low-dM controller to resize')
    if state.get('retained_workers',0):
        raise RuntimeError('Previous handover is still draining; keep its workers and controller')
    captured=[]; fds=[]
    os.kill(pid, signal.SIGSTOP)
    try:
        for _ in range(100):
            if all(fields(p)[0] in ('T','t') for p in (proc/'task').iterdir()):
                break
            time.sleep(.02)
        else:
            raise RuntimeError('Dispatcher did not pause; refusing handover')
        children = {int(n) for s in (proc/'task').glob('*/children') for n in s.read_text().split()}
        for child in children:
            p=Path('/proc')/str(child)
            f=fields(p)
            if f[0] in ('Z','X'): continue
            a=argv(p)
            if not a or (b'--task-index' not in a and Path(os.fsdecode(a[0])).name=='ps'): continue
            if (int(f[1])!=pid or p.stat().st_uid!=os.getuid() or b'histograms' not in a or
                    b'--inventory' not in a or a[a.index(b'--inventory')+1]!=os.fsencode(inventory)
                    or b'--task-index' not in a):
                raise RuntimeError('Unidentified child: keeping original dispatcher')
            i=int(a[a.index(b'--task-index')+1])
            peak=next(int(l.split()[1])*1024 for l in (p/'status').read_text().splitlines() if l.startswith('VmHWM:'))
            floor = (3 << 30) if inventory.stem == 'nonjme' else 7*(1<<28)
            row=dict(index=i,pid=child,ticks=int(f[19]),booking=max(floor,peak*3//2+(1<<29)))
            if inventory.stem == 'nonjme':
                row['handoff_peak_rss_bytes'] = peak
            for num,name in ((1,'stdout'),(2,'stderr')):
                fd=os.open(p/'fd'/str(num),os.O_RDONLY|os.O_NONBLOCK)
                fds.append(fd)
                row[name]=(fd,os.fstat(fd).st_ino)
            captured.append(row)
        inherited=RetainedJMEWorkers(inventory,plan['tasks'],captured)
        if not owner() or not owns_lock():
            raise RuntimeError('Controller identity changed')
        os.kill(pid, signal.SIGTERM)  # only the dispatcher; workers and pipes survive
    except BaseException:
        for fd in fds: os.close(fd)
        raise
    finally:
        if proc.exists() and int(fields(proc)[19]) == ticks:
            os.kill(pid,signal.SIGCONT)
    print('retained',len(captured),'running workers from dispatcher',pid,flush=True)
    return inherited


def recovery_front(repair, ordinary, booked, repair_indices, width, limit=8):
    """First claim free repair slots, then fill remaining seats from the ordinary queue."""
    from itertools import islice
    room = max(0, limit - sum(i in repair_indices for i in booked))
    first = list(islice(repair, min(room, width)))
    return first + list(islice(ordinary, width - len(first)))


def run(workers_override=None, previous=None, nominal_workers=None, recover_jme=None, adopt_nonjme=None):
    from TROTASR.workflows.build_highdm_histogram import run_inventory
    from TROTASR.workflows.merge_nominal import merge
    from TROTASR.gnn4lowdm.configuration import configuration
    from TROTASR.utils.lowdm_control_links import era_projection
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    retained=None
    if sum(bool(x) for x in (previous, recover_jme, adopt_nonjme)) > 1:
        raise ValueError('Choose a single running phase for handover')
    previous = previous or recover_jme or adopt_nonjme
    if previous:
        path=DIRECTORY/('nonjme.json' if adopt_nonjme else 'jme.json' if recover_jme else 'nominal.json')
        plan=read_json(path)
        if not workers_override or workers_override > 116 or workers_override < 1:
            raise ValueError('Specify the bounded target worker count')
        if adopt_nonjme:
            from TROTASR.workflows.resources import holds_flock
            if not holds_flock(previous[0], path.with_suffix('.lock')):
                raise RuntimeError('Current non-JME phase lock belongs to a different owner')
            for prior in ('nominal','jme'):
                st = read_json(DIRECTORY/(prior+'.state.json'))
                if (st.get('status') != 'complete' or st.get('failed') != 0
                        or st.get('complete') != st.get('total') or not st['total']):
                    raise RuntimeError('Prior phase is unfinished: '+prior)
                for era in ERAS:
                    out=DIRECTORY/'merged'/prior/era
                    if (read_json(out/'histograms.summary.json').get('status') != 'complete'
                            or not (out/'histograms.json.gz').is_file()
                            or (prior == 'nominal' and not (out/'control_links.json.gz').is_file())):
                        raise RuntimeError('Prior merge is unfinished: '+prior+'/'+era)
        if recover_jme:
            from TROTASR.workflows.resources import holds_flock
            st = read_json(path.with_suffix('.state.json'))
            if (st.get('worker_ceiling') != workers_override or not st.get('failed') or
                    not any(r.get('status') == 'failed' for r in st['results'].values())):
                raise ValueError('Keep the ordinary JME ceiling and require actual failed inputs')
            if not holds_flock(previous[0], path.with_suffix('.lock')):
                raise RuntimeError('Current JME phase lock belongs to a different owner')
            nominal = DIRECTORY/'nominal.json'
            if not finished(nominal, read_json(nominal)) or not all(
                    (DIRECTORY/'merged'/'nominal'/era/name).is_file()
                    for era in ERAS for name in ('histograms.json.gz','control_links.json.gz')):
                raise RuntimeError('Cannot skip an unfinished nominal phase')
        retained=take_workers(*previous,path,plan)
    with (DIRECTORY/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if previous else fcntl.LOCK_NB))
        rows = plan['tasks'] if recover_jme or adopt_nonjme else prepare()
        print('registered intermediate MC:',len(rows),'files,',sum(t['entries'] for t in rows),'events',flush=True)
        for phase, _, _, workers in PHASES:
            if (recover_jme and phase == 'nominal') or (adopt_nonjme and phase != 'nonjme'):
                continue  # its six merges, links and already delivered fit remain untouched
            path = DIRECTORY/(phase+'.json')
            plan = read_json(path)
            if not finished(path, plan):
                # First product is a real inventory file, reused by the pool.
                i = min(range(len(rows)), key=lambda j: abs(rows[j]['entries']-2000))
                if retained is None:
                    print(phase, 'first shard',rows[i]['input'],flush=True)
                    subprocess.run([sys.executable,'-m','TROTASR','histograms','--inventory',str(path),
                                    '--task-index',str(i)],check=True,cwd=ROOT.parent)
                target=phase_workers(phase,workers,workers_override,nominal_workers)
                if run_inventory(path, target, retained_lowdm=retained,
                                 lowdm_repair=bool(recover_jme and phase == 'jme')) or not finished(path, plan):
                    raise RuntimeError('Incomplete '+phase+'; not advancing to the next phase')
                retained=None
            for era in ERAS:
                out = DIRECTORY/'merged'/phase/era/'histograms.json.gz'
                merge(path, era, out)
                if phase == 'nominal':
                    payload = read_json(out)
                    links = era_projection(payload, configuration(era), era)
                    write_json(out.with_name('control_links.json.gz'),
                               dict(revision=REVISION, era=era, source=str(out.relative_to(ROOT)),
                                    axes=['SR score','CR score','recoil'], coverage=payload['coverage'],
                                    overlaps={cat:{fam:{k:v.tolist() for k,v in cells.items()}
                                              for (c,fam),cells in links.items() if c == cat}
                                              for cat,_ in links}))
            print(phase,'complete',time.time(),flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=range(1,117),metavar='1..116')
    parser.add_argument('--nominal-workers',type=int,choices=range(1,117),metavar='1..116')
    parser.add_argument('--adopt-nominal',nargs=2,type=int,metavar=('PID','START_TICKS'))
    parser.add_argument('--adopt-nonjme',nargs=2,type=int,metavar=('PID','START_TICKS'),
                        help='Resize only the active non-JME pool, retaining its workers and completed files')
    parser.add_argument('--recover-jme',nargs=2,type=int,metavar=('PID','START_TICKS'),
                        help='Retain live JME jobs and retry failed inputs first, at most eight in the shared pool')
    args=parser.parse_args()
    run(args.workers,args.adopt_nominal,args.nominal_workers,args.recover_jme,args.adopt_nonjme)
