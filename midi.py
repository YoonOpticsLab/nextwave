# -*- coding: utf-8 -*-
"""
Created on Fri Sep  7 17:24:35 2018

@author: CLAB
"""

from rtmidi.midiutil import open_midiinput

class midi_control:
    def __init__(self):
        self.midiin = None      
        
    def init_midi(self,port=0):
        try:
            self.midiin,port_name = open_midiinput(port)
            print("Found %s"%port_name)
        except IOError:
            print("No MIDI found. It should be okay.")

    def poll_knobs(self):
        # Novation Launch Control
        
        # Knobs:
        # top_row: 21-28
        # bottom_row: 41-48

        # Buttons: 9-12, then 25-28
        
        if self.midiin==None:
            return None

        msg=self.midiin.get_message()
        #print( msg )
        if msg:

            msg,tim=msg
            #print( msg )
            if msg[0]==184: # CC
                which_CC=msg[1]
                value=msg[2]
                #print which_CC,value
                return which_CC,value
            elif msg[0]==176: # CC
                which_CC=msg[1]
                value=msg[2]
                #print which_CC,value
                return which_CC,value
            elif msg[0]==144: # note on, value should be 127
                #print(msg)
                return msg[1],msg[2]
            elif msg[0]==0: # note off, value should be 0
                #print(msg)
                return msg[1],msg[2]
                
            return None
        else: # no msg in queue
            return None 

    def close(self):
        if not self.midiin is None:
            self.midiin.close_port()    
        
if __name__=="__main__":
    import time
    demo=midi_control()
    demo.init_midi(0)
    
    while True:
        msg=demo.poll_knobs()
        print (msg )
        time.sleep(0.1)
    
    demo.close()
elif False:
    # AS a library, I will own a singleton (doesn't work; different processes..)
    midi1=midi_control()
    midi1.init_midi(0)
