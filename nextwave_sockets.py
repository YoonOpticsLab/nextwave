#  listener_thread = Thread(target=pyshmem.do_listen, args=[socket_callback] )
#  listener_thread.daemon=True # So application will terminate even if this thread is alive
#  listener_thread.start()    
from threading import Thread
import socket
import os
import time
import logging

log = logging.getLogger("sockets")

WINDOWS=(os.name == 'nt')

# Make sure these match the C++ Code
SOCKET_CAMERA=50007
SOCKET_CENTROIDING=50008
SOCKET_ALPAO=50010

class SocketDummy():
    def __init__(self,port):
        self.port=port
        self.s = None

    def init(self):
        return

    def send(self,msg):
        return

CONNECT_TIMEOUT_S=30  # How long to wait for engine.exe to open each port
CONNECT_RETRY_S=0.2

class SocketComponent():
    def __init__(self,port):
        self.port=port
        self.s = None

    def init(self):
        # The engine opens each port only once its plugin is running (after camera init, etc.),
        # and run_nextwave.bat starts the UI at the same time. So keep retrying until it's ready.
        deadline = time.monotonic() + CONNECT_TIMEOUT_S
        waiting_msg_shown = False
        while True:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.connect(("localhost", self.port))
                self.s = s
                if waiting_msg_shown:
                    log.info("Connected to engine on port %d", self.port)
                return
            except ConnectionRefusedError:
                s.close() # A failed socket can't be reused for another connect
                if time.monotonic() > deadline:
                    raise ConnectionRefusedError(
                        f"engine.exe never opened port {self.port} (waited {CONNECT_TIMEOUT_S} s). "
                        "Is the engine running, and is this plugin enabled in config.json?")
                if not waiting_msg_shown:
                    log.info("Waiting for engine on port %d...", self.port)
                    waiting_msg_shown = True
                time.sleep(CONNECT_RETRY_S)

    def send(self,msg):
        if not self.s is None:
            self.s.send(msg+b'\x00')

class NextwaveSocketComm():
    """ Class to manage:
          - Structures needed for realtime engine (boxes/refs, computed centroids, etc.)
          - Communication with the realtime engine (comm. over shared memory)
          - Computation of Zernikes, matrices for SVD, etc.
    """
    def __init__(self,ui):
        # TODO:
        self.ui = ui

    def init(self):
        if True: #"plugin_flir" in self.ui.json_data or "rawplayer" in self.ui.json_data:
            self.camera = SocketComponent(SOCKET_CAMERA)
            self.camera.init()
            time.sleep(0.5)

        self.centroiding = SocketComponent(SOCKET_CENTROIDING)
        self.centroiding.init()

        if "plugin_alpao" in self.ui.json_data or "plugin_alpao_pci" in self.ui.json_data:
            self.alpao = SocketComponent(SOCKET_ALPAO)
        else:
            log.info("No plugin_alpao / plugin_alpao_pci in config: using dummy AO socket")
            self.alpao = SocketDummy(SOCKET_ALPAO)
        self.alpao.init()

def do_listen(fn_callback, port):
   #fn_callback=args[0]

   listen_address=('localhost',port); #('127.0.0.1',27015);
   done=False

   while done==False:# Allow connect/reconnect forever

     print('Waiting for connection')

     with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) # prevent address in use error
        s.bind(listen_address)
        s.listen(1)
        conn, addr = s.accept()
        with conn:
            print(f"Connected by {addr}")
            while done==False:
                data = conn.recv(1024) # Don't think this number matters too much

                if len(data)==0:
                    time.sleep(0.1)
                    continue
                    
                print(data)

                if data==b'reset':
                    done=False
                    break
          
                elif data==b'quit':
                    done=True
                    sys.exit()
                    break
                    
                elif b'next' in data:
                    amt=int(data[5:])
                    fn_callback('next',amt)
                    
                elif data[0:4]==b"send":
                    str_dim=data[5:]
                    dims=str_dim.split(b',');
                    dims = np.array( [int(dim1) for dim1 in dims] )
                    #print (dims)

                    size_single = 4
                    size_total=np.prod(dims)*size_single
                    
                    shmem = mmap.mmap(-1, size_total ,"shm")
                    shmem.seek(0)
                    buf = shmem.read(size_total)
                    data = np.frombuffer(buf, dtype=np.float32).reshape(dims)
                    shmem.close()
                    
                    fn_callback('data',data)
                    
                    break
            
     
