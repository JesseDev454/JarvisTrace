"""Low-overhead Windows counters for the isolated JarvisTrace harness."""
from collections import defaultdict
import ctypes
import os
import time

import psutil


PDH = [
    r'\Memory\Committed Bytes', r'\Memory\Commit Limit', r'\Memory\Available Bytes',
    r'\Memory\Pages Input/sec', r'\Memory\Page Reads/sec', r'\Memory\Pages Output/sec',
    r'\System\Context Switches/sec', r'\System\Processor Queue Length',
    r'\PhysicalDisk(_Total)\Avg. Disk sec/Read', r'\PhysicalDisk(_Total)\Avg. Disk sec/Write',
    r'\PhysicalDisk(_Total)\Current Disk Queue Length', r'\Processor Information(_Total)\Processor Frequency',
    r'\Processor Information(_Total)\% Processor Performance',
]
GPU = ('timestamp,pstate,clocks.gr,clocks.mem,power.draw,power.limit,utilization.gpu,'
       'memory.used,temperature.gpu,clocks_event_reasons.hw_thermal_slowdown')


def launch_counters(env, run, services, launch):
    launch(env,run,services,'monitor_pdh',['typeperf',*PDH,'-si','1'])
    launch(env,run,services,'monitor_gpu',['nvidia-smi','--query-gpu='+GPU,
                                           '--format=csv,noheader,nounits','--loop-ms=1000'])


class SystemPowerStatus(ctypes.Structure):
    _fields_ = [('ACLineStatus',ctypes.c_ubyte),('BatteryFlag',ctypes.c_ubyte),
                ('BatteryLifePercent',ctypes.c_ubyte),('SystemStatusFlag',ctypes.c_ubyte),
                ('BatteryLifeTime',ctypes.c_ulong),('BatteryFullLifeTime',ctypes.c_ulong)]


def ac_line():
    if os.name != 'nt':
        return None
    status=SystemPowerStatus()
    return int(status.ACLineStatus) if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) else None


def collect(run, services, stop):
    # Only refresh the wide PID/parent inventory every eight seconds. Sample
    # the interesting process instances separately on a continuous schedule.
    from scripts.stage84_sustained import group_process, json_line

    collector=psutil.Process()
    roles={}
    next_map=0.
    psutil.cpu_percent()
    last={}
    while not stop.is_set():
        began=time.perf_counter()
        collector_before=time.process_time()
        wide = began>=next_map
        if wide:
            roots={p.pid:name for name,p in list(services.items()) if p.poll() is None}
            roots[collector.pid]='monitor_runner'
            table={p.pid:p.info for p in psutil.process_iter(['pid','name','ppid','create_time'],ad_value=None)}
            def role(pid, seen=()):
                if pid in roots:
                    return roots[pid]
                if pid not in table or pid in seen:
                    return 'other_background'
                item=table[pid]
                parent=role(item['ppid'],(*seen,pid))
                if parent in roots.values() and parent!='monitor_runner':
                    return parent
                return group_process(item['name'] or '',parent)
            roles={p:(role(p),item['create_time'],item['name']) for p,item in table.items() if p}
            roles={p:value for p,value in roles.items() if value[0]!='other_background'}
            next_map=began+8
        groups=defaultdict(lambda:dict(rss=0,private=0,processes=0,cpu_percent=0.,page_faults_delta=0))
        instances=[]
        for pid,(name,created,exe) in roles.items():
            owned = name in roots.values()
            if not wide and not owned:
                continue
            try:
                proc=psutil.Process(pid)
                if proc.create_time()!=created:
                    continue
                # num_ctx_switches can be expensive while Windows enumerates
                # other processes. Use the system PDH stream for that signal.
                with proc.oneshot():
                    mem=proc.memory_info()
                    cpu=sum(proc.cpu_times()[:2])
                    threads=proc.num_threads() if wide and owned else None
                    handles=proc.num_handles() if wide and owned else None
                faults=getattr(mem,'num_page_faults',0)
            except (psutil.Error,OSError):
                continue
            previous=last.get((pid,created),(began,cpu,faults))
            scope=groups[name]
            private=getattr(mem,'private',0)
            scope['rss']+=mem.rss
            scope['private']+=private
            scope['processes']+=1
            scope['page_faults_delta']+=max(0,faults-previous[2])
            scope['cpu_percent']+=100*max(0,cpu-previous[1])/max(.1,began-previous[0])/psutil.cpu_count()
            last[(pid,created)]=(began,cpu,faults)
            if name in ('jarvis_worker','jarvis_api','mediamtx','ts_finalizer','publisher_a','publisher_b',
                        'monitor_gpu','monitor_pdh','monitor_runner'):
                instances.append(dict(pid=pid,start=created,name=exe,role=name,rss=mem.rss,private=private,
                                      threads=threads,handles=handles,faults=faults))
        if wide:
            last={key:value for key,value in last.items() if key[0] in roles and roles[key[0]][1]==key[1]}
        memory=psutil.virtual_memory()
        json_line(run/'resources-fast.jsonl',ram=memory.used,available_memory=memory.available,
                  cpu=psutil.cpu_percent(),ac_line=ac_line(),wide_inventory=wide,groups=groups,instances=instances,
                  collection_ms=(time.perf_counter()-began)*1000,cpu_ms=(time.process_time()-collector_before)*1000)
        stop.wait(max(.05,2-(time.perf_counter()-began)))
