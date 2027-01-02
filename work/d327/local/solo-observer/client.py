"""Developer-side client for one reviewed, isolated b8 instance. No content or identifiers in receipts."""
from pathlib import Path
import contextlib,hashlib,http.client,json,os,re,runpy,socket,subprocess,threading,time
p=Path(__file__).resolve().parent
assert __debug__
meter=p/'meter.py'
assert not meter.is_symlink() and hashlib.sha256(meter.read_bytes()).hexdigest()=='fdd41c3c585eb14d396620ca86238f68b01870b5d1042e2eeb34bff25c855de6'
m=runpy.run_path(str(meter))
check=m['require'];now=time.monotonic_ns
addr='127.0.0.1:18370'
def key(k):
    check(type(k)==str and re.fullmatch(r'hm1_[a-f0-9]{64}',k));return k
class Protocol(http.client.HTTPConnection):
    def connect(self):
        raise RuntimeError('client may not reconnect')
    def __init__(self,sock,stop,timeout=4580):
        super().__init__(addr,timeout=40)
        self.sock=sock;self.sock.settimeout(40)
        self.abort=stop;self.limit=now()+timeout*10**9
        self.end=threading.Event()
        def cancel():
            while not self.end.wait(.02):
                if self.abort.is_set() or now()>self.limit:
                    try:sock.shutdown(socket.SHUT_RDWR)
                    except OSError:pass
                    return
        self.watcher=threading.Thread(target=cancel,daemon=True)
        self.watcher.start()
    def guard(self):
        if self.abort.is_set():raise InterruptedError
        if now()>self.limit:raise TimeoutError
    def close(self):
        self.end.set();self.watcher.join(1)
        super().close()
    def send_one(self,route,expect,mime,auth=None,data=None):
        self.guard()
        check(self.sock is not None and (route in ('/health','/ready','/admin/keys','/metrics','/v1/chat/completions') or re.fullmatch('/admin/keys/[1-9][0-9]{0,18}/revoke',route)))
        headers={'Accept':mime}
        if auth is not None:headers['Authorization']='Bearer '+key(auth)
        if data is not None:
            check(type(data)==bytes and len(data)<=16*2**20)
            headers['Content-Type']='application/json'
        self.request('GET' if data is None else 'POST',route,body=data,headers=headers)
        r=self.getresponse()
        if r.status!=expect:
            r.close();raise ValueError('unexpected status '+str(r.status))
        check(r.version==11 and not r.will_close and r.getheader('Content-Encoding') in (None,'identity'))
        check(r.headers.get_content_type()==mime and (r.chunked or r.length is not None))
        self.guard()
        return r
    def get_value(self,route,expect=200,auth=None,data=None):
        metrics=route=='/metrics'
        with self.send_one(route,expect,'text/plain' if metrics else 'application/json',auth,data) as r:
            cap=(1<<18) if metrics else (1<<13)
            raw=r.read(cap+1)
            check(len(raw)<=cap and r.read(1)==b'' and r.length in (None,0))
            val=raw.decode('utf8');self.guard()
            return m['metrics'](val) if metrics else m['strict'](val)
    def ready(self):
        check(self.get_value('/health')=={'status':'ok'})
        val=self.get_value('/ready')
        check(val.get('status')=='ready' and all(val.get(k) is True for k in ('backend','audio','armor')))
    def create(self,admin):
        rec=self.get_value('/admin/keys',201,admin,b'{"admin":false,"armor_default":true}')
        check(rec['armor_default'] is True and rec['admin'] is False and rec['raw_key']!=admin)
        return m['num'](rec['id'],1),m['num'](rec['user_id'],1),key(rec['raw_key'])
    def purge(self,admin,kid):
        check(self.get_value('/admin/keys/'+str(m['num'](kid,1))+'/revoke',200,admin,b'{}')=={'revoked':kid})
        self.ready()
    def decode(self,body,auth):
        check(type(body)==bytes and 1<=len(body)<=16*2**20)
        stream=m['Stream'](now())
        with self.send_one('/v1/chat/completions',200,'text/event-stream',auth,body) as r:
            stream.opened(now());buf=b''
            while True:
                self.guard()
                b=r.read1(65536)
                t=now()
                if not b:
                    check(not buf and r.length in (None,0));break
                buf+=b;parts=buf.split(b'\n\n');buf=parts.pop()
                check(len(buf)<1<<20)
                for frame in parts:stream.frame(frame,t)
            stream.close(t)
        self.guard()
        return stream
    def solo(self,admin,body):
        self.ready()
        kid,uid,user=self.create(admin)
        before=self.get_value('/metrics',auth=admin)
        check(before['int']['halomesh_requests_total']==before['int']['halomesh_prefix_lookups_total']==0)
        check(not before['per_model'] and not before['per_user'])
        stream=self.decode(body,user)
        after=self.get_value('/metrics',auth=admin)
        result=m['single'](before,after,stream,uid)
        self.purge(admin,kid)
        return result
@contextlib.contextmanager
def tunnel(lead,stop):
    check(not stop.is_set())
    sockets=socket.socketpair()
    client,peer=sockets
    t0=now()
    with client,peer,subprocess.Popen([*lead['basic'],'-W',addr,lead['nodes'][0]],stdin=peer,stdout=peer,
                stderr=subprocess.DEVNULL,start_new_session=True) as proc:
        peer.close()
        try:
            with contextlib.closing(Protocol(client,stop)) as api:
                api.ready()
                yield api,now()-t0
        finally:
            try:proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:proc.wait(3)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(3)
