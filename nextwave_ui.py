

from PyQt5.QtWidgets import (QMainWindow, QLabel, QSizePolicy, QApplication, QPushButton,
                             QHBoxLayout, QVBoxLayout, QGridLayout, QScrollArea, QMessageBox,
                             QWidget, QGroupBox, QTabWidget, QTextEdit, QSpinBox, QDoubleSpinBox, QSlider,
                             QFileDialog, QCheckBox, QDialog, QFormLayout, QDialogButtonBox, QLineEdit)

from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut

from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QFont
from PyQt5.QtCore import Qt, QTimer, QEvent, QLineF, QPointF, QPoint, pyqtSignal, pyqtSlot

import PyQt5.QtGui as QtGui
import PyQt5.QtCore as QtCore

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt

import pyqtgraph as pg
from pyqtgraph.parametertree import Parameter, ParameterTree
from pyqtkeybind import keybinder

import numpy as np
import sys
import os
import json
import logging

import matplotlib.cm as cmap

from nextwave_code import NextwaveEngine
from nextwave_ui_create import (createUI as _createUI, QIMAGE_HEIGHT, QIMAGE_WIDTH, DOCK_STATE_VERSION, DISPLAY_TOGGLES,
                               MAIN_HEIGHT_WIN, MAIN_WIDTH_WIN,
                               CAM_EXPO_MIN, CAM_EXPO_MAX, CAM_EXPO_STEPS, CAM_GAIN_MIN, CAM_GAIN_MAX)
from nextwave_sockets import NextwaveSocketComm

from nextwave_widgets import ZernikeDialog, BoxInfoDialog, ActuatorPlot, MyBarWidget, ConditionDialog, IntensityDialogX, ConditionPlot

from nextwave_midi import nextwave_midi

from threading import Thread

from zernike_functions import calc_rms

import scipy # For scipy.stats.mode: auto background

import xml.etree.ElementTree as ET

USE_JOYSTICK=False
if USE_JOYSTICK:
    import joystickapi

WINDOWS=(os.name == 'nt')

import nwpaths
from nwpaths import config_path, output_path # Config folder (command line) and output folder

def ui_state_file():
    return config_path("ui_state.json") # Remembered UI values (exposure, etc.)

# TODO: Configurable?
# These not used anymore:
SPOTS_HEIGHT_WIN=768
SPOTS_WIDTH_WIN=768

# This is used, but should be based on image, not hard-coded:
SPOTS_WIDTH_WIN_MINIMUM=640 # The spots view scrolls; 1024 made the window wider than a 1920 screen

ARROW_MAGNITUDE=10

def clear_widget_list(layout1,nkeep=0):
  idx=layout1.count()
  while(nkeep > 0):
   idx -= 1
   widget1 = layout1.itemAt(idx).widget()
   widget1.setParent(None) # Removes the widget

class NextWaveMainWindow(QMainWindow):
 signal_static_set = pyqtSignal(int, float)
 signal_zero = pyqtSignal()
 signal_loop_toggle = pyqtSignal()
 signal_command_record = pyqtSignal()

 def __init__(self):
    super().__init__(parent=None)

    self.engine = NextwaveEngine(self)

    # self.worker=Worker();
    #self.worker_thread=QThread()
    #self.worker.moveToThread(self.worker_thread);
    #self.worker_thread.start();

    self.updater = QTimer(self);
    self.updater.timeout.connect(self.update_ui)

    self.updater_dm = QTimer(self);
    self.updater_dm.timeout.connect(self.update_ui_dm)

    # Heartbeat to the engine, from this (the UI) thread: if the UI crashes or freezes,
    # the engine notices and shuts down instead of running on without it
    self.heartbeat_timer = QTimer(self)
    self.heartbeat_timer.timeout.connect(self.send_heartbeat)

    self.midi1 = nextwave_midi(self)

    self.draw_refs = False
    self.draw_boxes = True
    self.draw_centroids = True
    self.draw_arrows = False
    self.draw_crosshair = True
    self.iterative_first=True
    self.draw_pupil=False
    self.show_profiles = False # Line profiles under the cursor
    self.profile_xy = None     # Cursor position in image pixels, or None
    self.spot_pixmap_base = None # Last spot image with overlays, before zoom scaling
    self.spot_raw = None         # Its pixel values (for the profiles)
    self.draw_predicted=False
    self.box_info = -1
    self.box_info_dlg = BoxInfoDialog("HiINFO",self)

    self.mode_offline = False

    self.offline_curr=0
    self.chkLoop = QCheckBox("Close AO Loop") # This is needed for engine.mode_init, called in our init. Will be replaced by chkbox widget in our InitUI

    self.offline_dialog = ConditionDialog(self)
    # Made here, not in createUI: the engine builds the matrix (and draws this) before initUI
    self.condition_plot = ConditionPlot()
    #self.dialog_intensityX = IntensityDialogX(self)

    self.static = 0;
    self.static2= 0;
    self.static4= 0;
    self.static12= 0;
    self.command_record=False;
    
    self.defocus_pos0=0;
    self.defocus_pos1=0;
    
    self.scale_num=2
    self.scales=[512,768,1024,1536,2048]

    self.image_pixels = np.zeros( (10,10))
    
    keybinder.init()
    keybinder.register_hotkey(self.winId(), "F7", self.on_hotkey_pressed)


    
 def on_hotkey_pressed(self):
     # THIS IS NOT WORKING
     print("Global hotkey activated!")    

 def load_ui_state(self):
    # Runtime values remembered between sessions (separate from hand-edited config.json)
    try:
        with open(ui_state_file()) as f:
            self.ui_state = json.load(f)
    except (OSError, ValueError):
        self.ui_state = {}

 def save_ui_state(self, key, val):
    self.ui_state[key] = val
    try:
        with open(ui_state_file() + ".tmp", "w") as f:
            json.dump(self.ui_state, f, indent=4)
        os.replace(ui_state_file() + ".tmp", ui_state_file())
    except OSError as e:
        logging.getLogger("ui").warning("Couldn't save UI state: %s", e)

 def remember_widget(self, widget, key, handler, default=None):
    # Restore saved value (or default) into a slider/checkbox, apply it, then save on each change
    is_check = isinstance(widget, QCheckBox)
    val = self.ui_state.get(key, default)
    if val is not None:
        widget.blockSignals(True)
        if is_check:
            widget.setChecked(bool(val))
        else:
            widget.setValue(val)
        widget.blockSignals(False)
        handler() # Explicit: setValue doesn't signal if unchanged
    if is_check:
        widget.stateChanged.connect(lambda state: self.save_ui_state(key, widget.isChecked()))
    else:
        widget.valueChanged.connect(lambda v: self.save_ui_state(key, v))

 def params_json(self):
    f=open(config_path("config.json"))
    self.json_data = json.load(f)
    f.close()

    self.cx=self.json_data["params"]["cx"]
    self.cy=self.json_data["params"]["cy"]
    # Pupil diameter at the eye (mm). Optional: if left out, OPTICS_PupilDiameter in the XML is used
    self.pupil_diam=self.json_data["params"].get("pupil_diam")
    self.offline_only=self.json_data["params"]["offline_only"]

    self.params = [
        {'name': 'UI', 'type': 'group', 'title':'User interface', 'children': [
            {'name': 'update_rate', 'type': 'int', 'value': 200, 'title':'Display update rate (ms)', 'limits':[50,2000]},
            {'name': 'update_rate_dm', 'type': 'int', 'value': 80, 'title':'DM Display update rate (ms)', 'limits':[50,2000]},
            {'name': 'show_boxes', 'type': 'bool', 'value': True, 'title':'Show search boxes'},
            {'name': 'show_arrows', 'type': 'bool', 'value': False, 'title':'Show arrows'},
            {'name': 'arrow_length', 'type': 'float', 'value': ARROW_MAGNITUDE, 'title':'Arrow vector length (x)', 'limits':[0.1,1000]}
        ]}
        ]
    # Saved values (ui_state.json, same names as here) override the defaults above
    for item in self.params[0]['children']:
        item['value'] = self.ui_state.get(item['name'], item['value'])

    self.params_offline= [
        {'name': 'system', 'type': 'group', 'title':'System Params', 'children': [
            {'name': 'wavelength', 'type': 'int', 'value': 830, 'title':'Wavelength (nm)', 'limits':[50,2000]},
        ]}
        ]

    self.params_offline_matlab = [
        {'name': 'system', 'type': 'group', 'title':'System Params', 'children': [
            {'name': 'wavelength', 'type': 'int', 'value': 830, 'title':'Wavelength (nm)', 'limits':[50,2000]},
        ]}
        ]

    self.p = Parameter.create(name='params', type='group', children=self.params)
    self.params = self.p.saveState()
    self.apply_params()

    self.p_offline = Parameter.create(name='params_offline', type='group', children=self.params_offline)
    self.params_offline = self.p_offline.saveState()


 def apply_params(self):
    self.updater.start(self.get_param("UI","update_rate"))
    self.updater_dm.start(self.get_param("UI","update_rate_dm"))
    self.draw_boxes = self.get_param("UI","show_boxes")
    self.draw_arrows = self.get_param("UI","show_arrows")
    for attr in self.DISPLAY_TREE_PARAMS: # Settings > Apply: keep the display checkboxes in step
        chk = getattr(self, "display_checks", {}).get(attr)
        if chk is not None:
            chk.blockSignals(True); chk.setChecked(bool(getattr(self, attr))); chk.blockSignals(False)
    self.arrow_length = self.get_param("UI","arrow_length")
    for name, item in self.params["children"]["UI"]["children"].items():
        self.save_ui_state(name, item["value"])

 def toggle_ui_param(self, name):
    # Keyboard toggle of a bool setting: update settings tree too, and remember it
    val = not self.get_param("UI", name)
    self.set_ui_param(name, val)
    return val

 def set_ui_param(self, name, val):
    self.set_param("UI", name, val)
    self.p.child("UI", name).setValue(val)
    self.save_ui_state(name, val)

 # Offline-only: always start off (the predictions only exist after an offline run)
 DISPLAY_NOT_REMEMBERED = ("draw_predicted",)

 # Display toggles whose value also lives in the Settings tree (UI group)
 DISPLAY_TREE_PARAMS = {"draw_boxes": "show_boxes", "draw_arrows": "show_arrows"}

 def set_display(self, attr, val):
    # One place for every spot-image display toggle: checkbox, keyboard and Settings all come here
    val = bool(val)
    setattr(self, attr, val)
    if attr in self.DISPLAY_TREE_PARAMS:
        self.set_ui_param(self.DISPLAY_TREE_PARAMS[attr], val)
    elif attr not in self.DISPLAY_NOT_REMEMBERED:
        self.save_ui_state("display_" + attr, val)
    if attr == "show_profiles" and not val:
        self.profile_xy = None
    chk = getattr(self, "display_checks", {}).get(attr)
    if chk is not None and chk.isChecked() != val:
        chk.blockSignals(True)
        chk.setChecked(val)
        chk.blockSignals(False)
    self.show_spot_pixmap()

 def restore_display_toggles(self):
    # Remembered on/off for the toggles that aren't in the Settings tree
    for attr, title, key, tip in DISPLAY_TOGGLES:
        if (attr not in self.DISPLAY_TREE_PARAMS and attr not in self.DISPLAY_NOT_REMEMBERED
                and ("display_" + attr) in self.ui_state):
            self.set_display(attr, self.ui_state["display_" + attr])

 def offline_load_image(self):
    ffilt=' Movies (*.avi);; BMP Images (*.bmp);; BMP Directory (*.bmp);; Binary files (*.bin);; files (*.*)'
    thedir = QFileDialog.getOpenFileNames(self, "Choose file",
                ".", ffilt );

    if len(thedir)>0:
        print( thedir , thedir[0])
        self.btn_off.setText(thedir[0][0])
        self.engine.offline.load_offline(thedir)
        self.mode_offline = True
        self.chkOfflineAlgorithm.setChecked(True)

 def offline_load_background(self):
    ffilt='Movies (*.avi);; Binary files (*.bin);; BMP Images (*.bmp);; files (*.*)'
    thedir = QFileDialog.getOpenFileNames(self, "Choose background file", ".", ffilt );
    if len(thedir)>0:
        print( thedir , thedir[0])
        self.btn_off_back.setText(thedir[0][0])
        self.engine.offline.load_offline_background(thedir)

 def offline_config(self):
    ffilt='XML config files (*.xml);; JSON config files (*.json);; All files (*.*)'
    thedir = QFileDialog.getOpenFileNames(self, "Choose file in directory",
                ".", ffilt );

    if len(thedir)>0:
        print( thedir )

    return

 def update_ui(self):

    if USE_JOYSTICK:
        ret, info = joystickapi.joyGetPosEx(id)
        if ret:
            btns = [(1 << i) & info.dwButtons != 0 for i in range(caps.wNumButtons)]
            if btns[1]:
                #chkLoop.setChecked( False )
                chkActivateMetric.setChecked( False )
                print("GOT IT")

    image_pixels = self.engine.receive_image()
    self.image_pixels = np.log10(image_pixels) / np.log10(255) * 255
    
    if not self.mode_offline and not self.offline_only: # TODO: Put offline intelligence into engine itself
      self.engine.receive_centroids()
      self.engine.compute_zernikes()

    qimage = QImage(image_pixels, image_pixels.shape[1], image_pixels.shape[0],
                 QImage.Format_Grayscale8)
    pixmap = QPixmap(qimage)
    self.image = pixmap

    painter = QPainter()
    painter.begin(pixmap)
    # Antialiased, at true (fractional) positions: boxes are ~18.45 px apart, so without this
    # each line snaps to a whole pixel and the outlines show a repeating alias pattern
    painter.setRenderHint(QPainter.Antialiasing)

    if self.draw_arrows:
        #conicalGradient gradient;
		#gradient.setCenter(rect().center());
		#gradient.setAngle(90);
		#gradient.setColorAt(1.0, Qt::black);
		#gradient.setColorAt(0.0, palette().background().color());
        pen = QPen(Qt.green, 2)
        painter.setPen(pen)
        arrows=[QLineF(self.engine.ref_x[n],
                       self.engine.ref_y[n],
                       self.engine.ref_x[n] + (self.engine.centroids_x[n]-self.engine.ref_x[n])*self.arrow_length,
                       self.engine.ref_y[n] + (self.engine.centroids_y[n]-self.engine.ref_y[n])*self.arrow_length) for n in np.arange(0,self.engine.num_boxes)]
        painter.drawLines(arrows)

    if self.draw_refs and self.engine.num_boxes>0: # and self.engine.mode>1:
        pen = QPen(Qt.green, 2.0)
        painter.setPen(pen)
        points_ref=[QPointF(self.engine.ref_x[n],self.engine.ref_y[n]) for n in np.arange(self.engine.ref_x.shape[0])]
        painter.drawPoints(points_ref)

    if self.draw_boxes and self.engine.num_boxes>0: # and self.engine.mode>1:
    #if self.get_param("UI","show_boxes"):

        dark_blue = QtGui.QColor.fromRgb(0,0,200)

        pen = QPen(dark_blue, 1.00, Qt.DotLine)
        painter.setPen(pen)
        BOX_BORDER=2
        box_size_pixel = self.engine.box_size_pixel
        boxes1=[QLineF(self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER, # top
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER) for n in np.arange(self.engine.box_x.shape[0])]

        painter.drawLines(boxes1)
        boxes1=[QLineF(self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER, # bottom
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in np.arange(self.engine.box_x.shape[0])]
        painter.drawLines(boxes1)
        boxes1=[QLineF(self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER, # left
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in np.arange(self.engine.box_x.shape[0])]
        painter.drawLines(boxes1)
        boxes1=[QLineF(self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER, # right
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in np.arange(self.engine.box_x.shape[0])]
        painter.drawLines(boxes1)

        idx_bads=np.where(np.any(
            (np.isnan(self.engine.centroids_x),
            self.engine.centroid_valid==0),0) )[0]
        pen = QPen(Qt.red, 1.00, Qt.SolidLine)
        painter.setPen(pen)
        #print( idx_bads, end='')        
        bad_boxes=[QLineF(self.engine.box_x[n]-box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in idx_bads]
        painter.drawLines(bad_boxes)
        bad_boxes=[QLineF(self.engine.box_x[n]-box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]-box_size_pixel/2-BOX_BORDER) for n in idx_bads]
        painter.drawLines(bad_boxes)

    if self.box_info>=0 and self.engine.num_boxes>0:
        pen = QPen(Qt.yellow, 1.00, Qt.SolidLine)
        painter.setPen(pen)
        BOX_BORDER=2
        box_size_pixel = self.engine.box_size_pixel
        # Do as a list comprehension just for consistency with above
        boxes1=[QLineF(self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER, # top
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER) for n in [self.box_info] ]
        painter.drawLines(boxes1)
        boxes1=[QLineF(self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in [self.box_info] ]
        painter.drawLines(boxes1)
        boxes1=[QLineF(self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in [self.box_info] ]
        painter.drawLines(boxes1)
        boxes1=[QLineF(self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]-box_size_pixel/2+BOX_BORDER,
                       self.engine.box_x[n]+box_size_pixel/2-BOX_BORDER,
                       self.engine.box_y[n]+box_size_pixel/2-BOX_BORDER) for n in [self.box_info] ]
        painter.drawLines(boxes1)

    # Centroids:
    if self.draw_centroids and self.engine.num_boxes>0: #and self.engine.mode>1:
        #for ncen,cen in enumerate(self.centroids_x):
            #if np.isnan(cen):
                #print(ncen,end=' ')

        pen = QPen(Qt.red, 1.0)
        painter.setPen(pen)
        points_centroids=[QPointF(self.engine.centroids_x[n],self.engine.centroids_y[n]) for n in np.arange(self.engine.num_boxes)]
        painter.drawPoints(points_centroids)

    if self.draw_crosshair:
        pen = QPen(Qt.red, 1.5)
        painter.setPen(pen)
        CROSSHAIR_SIZE=30
        xlines=[QLineF(self.cx+0, # right
                       self.cy-CROSSHAIR_SIZE,
                       self.cx-0, # right
                       self.cy+CROSSHAIR_SIZE),
                QLineF(self.cx+CROSSHAIR_SIZE, # right
                       self.cy+0,
                       self.cx-CROSSHAIR_SIZE, # right
                       self.cy-0)
                ]

        painter.drawLines(xlines)

    # OFFLINE:
    if self.draw_predicted and hasattr(self.engine.offline, "est_x"): # Only exists after an offline run
         pen = QPen(Qt.green, 1.0)
         painter.setPen(pen)
         points_centroids=[QPointF(self.engine.offline.est_x[n],self.engine.offline.est_y[n]) for n in np.arange(self.engine.num_boxes)]
         painter.drawPoints(points_centroids)

    if self.draw_pupil:
        pen = QPen(Qt.red, 1.5)
        painter.setPen(pen)
        painter.drawEllipse( QPoint(self.cx,self.cy),  self.engine.pupil_radius_pixel, self.engine.pupil_radius_pixel ) 
       
    if self.draw_pupil and False: # OLD CODE.. Offline prediction?
        pen = QPen(Qt.green, 1.5)
        painter.setPen(pen)
        CROSSHAIR_SIZE=50
        cx=self.engine.cx_best #engine.opt1[0]
        cy=self.engine.cy_best #engine.opt1[1]
        rx=self.engine.opt1[2] * self.engine.box_size_pixel
        #print(rx)
        CROSSHAIR_SIZE=rx 
        xlines=[QLineF(cx+0, # right
                       cy-CROSSHAIR_SIZE,
                       cx-0, # right
                       cy+CROSSHAIR_SIZE),
                QLineF(cx+CROSSHAIR_SIZE, # right
                       cy+0,
                       cx-CROSSHAIR_SIZE, # right
                       cy-0),
                QLineF(cx-rx/2**0.5,
                       cy-rx/2**0.5,
                       cx+rx/2**0.5,
                       cy+rx/2**0.5),
                QLineF(cx-rx/2**0.5,
                       cy+rx/2**0.5,
                       cx+rx/2**0.5,
                       cy-rx/2**0.5)
                ]
                
        painter.drawLines(xlines)


    painter.setFont( QFont("Arial",70) );
    #painter.drawText( QPoint(10, 60), "%03d"%np.max( self.engine.image_bytes) );
    if not(self.static2==0):
        painter.drawText( QPoint(10, 80), "2=%0.3f"%( self.static2) );
    if not(self.static==0):
        painter.drawText( QPoint(10, 160), "3=%0.3f"%( self.static) );
    if not(self.static4==0):
        painter.drawText( QPoint(10, 240), "4=%0.3f"%( self.static4) );
    if not(self.engine.defocus==0):
        painter.drawText( QPoint(10, 350), "%0.3f"%( self.engine.defocus) );

    vectors=[np.sqrt( (self.engine.centroids_x[n]-self.engine.ref_x[n])**2 + 
               (self.engine.centroids_y[n]-self.engine.ref_y[n])**2
               ) for n in np.arange(0,self.engine.num_boxes)]

    #print( np.nanmean( vectors), np.nanstd(vectors) )
    # HTML INFO PAGE
    t='<!DOCTYPE html><html lang="en"><body>\n'
    t += f"Depth:{self.engine.defocus}\n"
    t += f"RMS:{np.nanmean(vectors)}\n"
    t += f"do_record:{int(self.command_record)}\n"
    t += "</body></html>"
    fil=open(output_path("index.html"),"wt")
    fil.writelines(t)
    fil.close()

    #im_buf=self.shmem_data.read(width*height)
    #bytez =np.frombuffer(im_buf, dtype='uint8', count=width*height )
    #ql1=[QLineF(100,100,150,150)]
    #painter.drawLines(ql1)
    painter.end()

    if self.box_info>=0:
        if not self.box_info_dlg.isVisible():
            self.box_info_dlg.setGeometry(self.box_info_loc[0]+40,self.box_info_loc[1],100,100)
            self.box_info_dlg.show()

        xUL=int( self.engine.box_x[self.box_info]-box_size_pixel//2 )
        yUL=int( self.engine.box_y[self.box_info]-box_size_pixel//2 )
        #box_pix=self.engine.image.copy()
        box_pix=self.engine.image_bytes[ yUL:yUL+int(box_size_pixel), xUL:xUL+int(box_size_pixel) ].copy()
        self.box_pix=box_pix
        # Centroid locations in this zoom box are relative to box upper left
        self.box_info_dlg.set_box(self.box_info, box_pix,
                                  self.engine.centroids_x[self.box_info]-xUL, self.engine.centroids_y[self.box_info]-yUL,
                                  self.engine.centroids_x[self.box_info], self.engine.centroids_y[self.box_info],
                                  self.engine.box_x[self.box_info], self.engine.box_y[self.box_info]
                                  )
        self.box_info_dlg.update_ui()
    else:
        self.box_info_dlg.hide()

    self.widget_centrals.setMinimumWidth(SPOTS_WIDTH_WIN_MINIMUM)
    self.spot_pixmap_base = pixmap
    self.spot_raw = image_pixels
    self.show_spot_pixmap()
    #print ('%0.2f'%bytez.mean(),end=' ', flush=True);

    #s=""
    #for n in np.arange(13):
        #s += 'Z%2d=%+0.4f\n'%(n+1,self.engine.zernikes[n])
    #self.text_status.setText(s)

    if not self.engine.zernikes is None:
        # Coefficients (um) are the same at the eye and at the lenslets, but diopters need the radius
        # at the eye: the lenslet-plane radius divided by the pupil magnification
        eye_radius_mm = self.engine.pupil_radius_mm / getattr(self.engine, "pupil_mag", 1.0)
        rms,rms5p,cylinder,sphere,axis=calc_rms(self.engine.zernikes, eye_radius_mm)
        # RMS history: one point per new set of Zernikes (not per refresh, so idle stays idle)
        if not np.array_equal(self.engine.zernikes, getattr(self, "_rms_last_zernikes", None), equal_nan=True):
            self._rms_last_zernikes = np.array(self.engine.zernikes, copy=True)
            z = np.asarray(self.engine.zernikes, dtype=float) # OSA j=1.. (index 0 is j=1)
            rms_lo = np.sqrt(np.nansum(z[2:5]**2)) # j=3-5: astigmatism, defocus
            rms_wf = self.wavefront_map.rms_of(z)
            rms_wfv = np.nan
            eng = self.engine
            vb = getattr(eng, "valid_boxes", None)
            if vb is not None and len(vb) == len(eng.norm_x):
                keep = np.asarray(vb, dtype=bool)
                if len(getattr(eng, "omits", [])) == len(keep):
                    keep = keep & (np.asarray(eng.omits) == 0)
                # Box centres in the Zernike fit's frame: unit pupil, y up (the fit uses -norm_y)
                rms_wfv = self.wavefront_map.rms_at(z, eng.norm_x[keep], -eng.norm_y[keep])
            self.rms_history.add(all=rms, lo=rms_lo, ho=rms5p, wf=rms_wf, wfv=rms_wfv)
        left_chars=15
        # Too few valid boxes: the values are the last good ones; show that by colour only, so the text
        # doesn't jump around
        held = getattr(self.engine, "zernikes_held", False) is True
        if held != getattr(self, "_stats_held", None):
            self._stats_held = held
            self.text_stats.setStyleSheet("QTextEdit { color: red; }" if held else "")
        str_stats=f"{'RMS':<15}= {rms:3.4f}\n"
        str_stats+=f"{'HORMS':<15}= {rms5p:3.2f}\n"
        str_stats+=f"{'Sphere(+cyl)':<15}= {sphere:3.2f}\n"
        #str_stats+=f"{'Sphere(-cyl)':<15}= {sphere:3.2f}\n"
        #str_stats+=f"{'Cylinder':<15}= {cylinder:3.2f}\n"
        #str_stats+=f"{'Axis(-cyl)':<15}= {axis:3.2f}\n"
        
        str_stats += f"Mean (x,y): {self.engine.mean_displacements[0]:4.2f},{self.engine.mean_displacements[1]:4.2f}\n" 
        str_stats += f" Zs: {self.engine.zernikes[0]:4.3f},{self.engine.zernikes[1]:4.3f}" 
        
        self.text_stats.setText(str_stats)
        #self.text_stats.setHtml(str_stats) # TODO: To get other colors, can embed <font color="red">TEXT</font><br>, etc.

    if not self.line_centerx.isModified():
      self.line_centerx.setText(str(self.cx) )
    if not self.line_centery.isModified():
      self.line_centery.setText(str(self.cy) )
    if not self.line_pupil_diam.isModified():
      # The eye's pupil (as in the XML), not the magnified one at the lenslets: Init multiplies
      # this by the magnification, so showing the magnified value would apply it twice
      self.line_pupil_diam.setText("%g" % round(self.engine.pupil_diam / getattr(self.engine, "pupil_mag", 1.0), 4))

    if not self.offline_only:
      if self.engine.fps0!=0:
          # TODO: get state
          s=""
          if self.engine.mode==3:
              s+="Running "
          if self.chkLoop.isChecked():
              s += "(AO) "
          s+="%3.2f FPS (%04.2f ms: %04.1f+%04.2f ms)"%(1000/self.engine.fps0,self.engine.fps0, float(self.engine.fps1), float(self.engine.fps2)  )
          s+="\nFrames: %d %d "%( self.engine.total_frames, self.engine.record_frames )
      else:
          s="Offline. %d boxes. %d zern terms"%(self.engine.num_boxes, self.engine.zterms_full.shape[0] )
    else:
        if self.engine.num_boxes>0:
          try:
            s="Offline. %d boxes. %d zern terms"%(self.engine.num_boxes, self.engine.zterms_full.shape[0] )
          except AttributeError:
            s="Offline. %d boxes. (please init)"%(self.engine.num_boxes )
        else:
          s="Ready."

    s+=" command:" + str(self.engine.influence_inv.shape)
    self.label_status0.setText(s)
    self.label_status0.setStyleSheet("color: rgb(0, 255, 0); background-color: rgb(0,0,0);")

    # TODO: Is this the right place for these? They could be in our setters/slider callback
    self.label_defocus.setText( 'Defocus: %0.3f'%self.engine.defocus )
    self.label_aogain.setText(  'AO Gain: %0.3f'%self.engine.aogain )
    self.label_aorate.setText(  'AO Delay: %d'%self.engine.aorate )
    self.label_aobleed.setText(  'AO Bleed: %0.3f'%self.engine.aobleed )
    self.label_dmfill.setText(  'DM Fill: %0.3f'%self.engine.dmfill )
    self.label_condition.setText(  'Cond #: %0.3f'%self.engine.condition )

    self.label_valid_acts.setText(  'Valid: %d+%d'%(len(self.engine.acts_inside), len(self.engine.acts_outside) ) )

    if not self.engine.zernikes is None:
     if len(self.engine.zernikes)>0:
      self.show_zernike_plot()
      self.wavefront_map.set_zernikes(self.engine.zernikes)

    if self.chkZonal.isChecked():
        self.engine.do_zonal( int(self.zonal_modes.value()), int(self.zs_for_apply.value()) )
        
 def show_zernike_plot(self):
    # TODO: Perhaps move all this code into the bar_plot object itself??
    self.bar_plot.clear()

    if self.bar_plot.terms_expanded:
        orders_list=np.arange(2,11)
    else:
        orders_list=np.arange(2,5)

    first_term=np.sum(orders_list[0]+1) # First time is sum of orders - 1
    nterms=orders_list[0]+1 # Nterms in first order
    last_term= first_term+nterms+1

    first_term -= 1 # To match the order in the Z array (zero-based issue maybe?)

    num_orders=len(orders_list)
    MAX_BAR_ORDERS=11 # TODO: Or could be based on displayed
    order_colors=[np.array(cmap.tab10(norder))*255 for norder in np.linspace(0.0,1,MAX_BAR_ORDERS)]

    for norder,order in enumerate(orders_list):
        colrx=order_colors[norder]
        zterms1=np.arange(first_term,first_term+nterms)
        xr=zterms1
        bgx = pg.BarGraphItem(x=zterms1+1, height=self.engine.zernikes[zterms1], width=1.0, brush=colrx)
        bar_max = np.nanmax(np.abs(np.append(self.engine.zernikes[zterms1], 0)))
        bars_max = bar_max if norder == 0 else max(bars_max, bar_max)
        first_term += nterms #=first_termzterms1[-1]+1
        nterms += 1
        self.bar_plot.addItem(bgx)

    #print( self.bar_plot.getViewBox().state['limits'] )
    # First_term will now be the first of the next order
    maxval=np.max( self.engine.zernikes[5:first_term-1] )
    minval=np.min( self.engine.zernikes[5:first_term-1] )

    if False: # TODO: indicate 3-5 out of range
    #for ntrunc in np.arange(3,6):
        if self.engine.zernikes[ntrunc-1]>maxval:
            itm=pg.ScatterPlotItem([ntrunc],[maxval],symbol="arrow_up",size=40)
            self.bar_plot.addItem(itm)
        elif self.engine.zernikes[ntrunc-1]<minval:
            itm=pg.ScatterPlotItem([ntrunc],[minval],symbol="arrow_down",size=40)
            self.bar_plot.addItem(itm)

    if False:
        if self.bar_plot.ylim_manual is None:
            if not np.isnan(maxval):
                lim = np.max( (np.abs(minval), np.abs(maxval)) )
                self.bar_plot.setYRange(-lim, lim)
        else:
            self.bar_plot.setYRange(-self.bar_plot.ylim_manual, self.bar_plot.ylim_manual)

    #self.bar_plot.getAxis('left').setTickSpacing(1, 0.1)
    #self.bar_plot.getAxis('left').setTickDensity(2)
    #colr2=np.array(cmap.Spectral(0.8))*255
    #bg2 = pg.BarGraphItem(x=np.arange(4)+3, height=self.engine.zernikes[5:9], width=1.0, brush=colr2)

    #self.bar_plot.addItem(bg3)
    self.bar_plot.showGrid(x=False,y=True)
    self.bar_plot.apply_ylim(bars_max)

 def update_ui_dm(self):
     
    self.midi1.check_and_process()
    
    self.actuator_plot.paintEvent_manual()

    # New method is to send the command somewhere else
    if False:
        if self.chkLoop.isChecked():
            self.sockets.alpao.send(b"L")
            self.actuator_plot.paintEvent_manual()
        else:
            #self.sockets.alpao.send(b"l")
            pass

 def set_follow(self,state):
    buf = ByteStream()
    buf.append(int(state)*2)
    self.shmem_boxes.seek(0)
    self.shmem_boxes.write(buf)
    self.shmem_boxes.flush()

 def show_zernike_dialog(self,which,callback):
     dlg = ZernikeDialog(which, callback,self)
     dlg.exec()

 def get_paramX(self,name_parent,name,level=None):
    if level==None:
        level=self.params['children'] # start at top
    print( level )
    for node in level:
        if node['name']==name_parent:
            return( self.get_param("",name,node["children"]) )
        else:
            if node['name']==name:
                return(node["value"])

 def get_param_xml(self,name):
     #print( self.params_xml_state )
     #print( self.params_params)
     val = self.params_xml_state["children"][name]["value"]
     try:
        val = float(val)
     except ValueError:
        pass # String. Keep as-is.
        
     return val

 def get_param(self,name_parent,name,offline=False):
     if name=="pupil_diam":
         try:
             val=float( self.line_pupil_diam.text() )
             print("From UI: %s"%val)
             if val>0:
                 return val
         except:
             pass # If UI not ready, get from the parameters

     if offline:
         return self.params_offline["children"][name_parent]["children"][name]["value"]
     else:
         return self.params["children"][name_parent]["children"][name]["value"]

 def set_param(self,name_parent,name,newval,offline=False):
    if offline:
        self.params["children"][name_parent]["children"][name]["value"] = newval
    else:
        self.params["children"][name_parent]["children"][name]["value"] = newval

 def pupil_changed(self):
   return # require init
     #val=float( self.line_pupil_diam.text() )
     #print("From UI: %s"%val)
     #self.engine.init_params() # will read from UI
     #self.engine.make_searchboxes(self.cx,self.cy)
  
 def init_config_ui(self):
     self.layout_config.addWidget(self.xml_param_tree,1,0,-1,4)
     try:
        self.setWindowTitle('NextWave: %s'%(self.xml_params["SessionName_name"]))
     except:
        self.setWindowTitle('NextWave: %s'%("NONAME"))

 def load_config(self):
    ffilt='MiniWave Config (*.xml);;'
    thedir = QFileDialog.getOpenFileNames(self, "Choose file", ".", ffilt );
    try:
     filename = thedir[0][0]
    except:
     return # cancel

    clear_widget_list(self.layout_config)
    self.reload_config(filename)
    self.edit_xml_filename.setText(filename)

 def load_mirror_file(self):
    ffilt='Mirror file (*.mir);;'
    thedir = QFileDialog.getOpenFileNames(self, "Choose file", ".", ffilt );
    try:
        filename = thedir[0][0]
    except:
        return # cancel   
    self.engine.load_mirror_file(filename)

 def reload_config(self,filename=None):
     if filename is None:
         filename = config_path(self.json_data["params"]["xml_file"])
     logging.getLogger("ui").info("XML config: %s", filename)
     tree = ET.parse(filename)
     root = tree.getroot()
     all_params={}
     processed=[]
     params_params=[]

     for child in root:
        # Make groupname unique by adding ones if necessary
        groupname=child.tag
        if groupname in processed:
            groupname += "1"
        processed += [groupname]

        for attrib1 in child.attrib:
            item_name="%s_%s"%(groupname,attrib1)
            value1=child.attrib[attrib1]
            all_params[item_name]=value1

            params1={'name':item_name, 'type':'str', 'value': str(value1), 'title':item_name}
            params_params += [params1]

     self.xml_params = all_params
     self.params_params = params_params
     self.xml_p = Parameter.create(name='xml_params', type='group', children=self.params_params)
     self.params_xml_state = self.xml_p.saveState()

     self.xml_param_tree = ParameterTree()
     self.xml_param_tree.setParameters(self.xml_p, showTop=False)

     pupil_diam =self.get_param_xml("OPTICS_PupilDiameter")

     self.send_mirror_serial() # A newly loaded XML may name a different mirror (plugin warns)

 def mirror_serial_from_xml(self):
     """The serial of the mirror in use: from MirrorDriver="ALPAODM_DLL.dll|BAX581" of the
     <MIRROR> with MirrorProvided="True" (the first <MIRROR> if none says)."""
     drivers = [k for k in self.xml_params if k.endswith("_MirrorDriver")]
     for key in drivers:
         group = key[:-len("_MirrorDriver")]
         if str(self.xml_params.get(group+"_MirrorProvided","True")).lower()=="true":
             return self.xml_params[key].split("|")[-1].strip()
     if drivers:
         return self.xml_params[drivers[0]].split("|")[-1].strip()
     return None

 def send_mirror_serial(self):
     """Tell the Alpao plugin which mirror to open. It opens it on the first message."""
     sockets = getattr(self, "sockets", None)
     if sockets is None or not hasattr(sockets, "alpao"):
         return # Not connected yet: main() sends it after sockets.init()
     serial = self.mirror_serial_from_xml()
     if not serial:
         logging.getLogger("ui").error("No MirrorDriver in the XML: can't tell the plugin which mirror to open")
         return
     logging.getLogger("ui").info("Mirror from XML: %s", serial)
     sockets.alpao.send(b"M" + serial.encode())
     #self.line_pupil_diam.setText(str(pupil_diam ) )

     #print (self.xml_params['OPTICS_PupilDiameter'])
     #self.box_um = self.get_param_xml("LENSLETS_LensletPitch")

 def params_apply_clicked(self):
     self.par= self.p.saveState()
     #print(self.par)
     self.params=self.par
     self.apply_params()

     # Auto-populate from parameters when the tab is shown:
    #self.tabWidget.tabBarClicked.connect(self.userSettings)
#def userSettings(self, tabIndex):
    #if tabIndex != 5:
     #self.param_tree.setParameters(self.p, showTop=False)

 def offline_move(self,n,restore_mode=False):
  self.offline_curr += n
  if self.offline_curr < 0:
   self.offline_curr = 0
  if self.offline_curr >= self.offline_nframes:
   self.offline_curr = self.offline_nframes-1

  #print("Offline move %d, curr=%d:"%(n,self.offline_curr) )
  self.engine.offline_frame(self.offline_curr)

  self.lbl_frame_curr.setText("%d/%d"%(self.offline_curr,self.offline_nframes) )

  if restore_mode:
   self.engine.offline.offline_navigate()

 def offline_goodbox(self):
  return
  #self.engine.offline_goodbox(self.offline_curr)

 # PANELS/layouts, etc.
 def initUI(self):
     _createUI(self)
    
    
 def calibration_status(self,s):
    print( s )
    #  self.label_status0.setText(s)
    
 def do_calibration(self):
    # The calibration tool is its own window (calibration.py), working on the shared memory
    # while NextWave keeps running. Open the loop before running the sequence.
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.Popen([sys.executable, os.path.join(here, "calibration.py"), os.path.abspath(nwpaths.CONFIG_DIR)],
                     cwd=here)
 
 def slider_metric_changed(self):
    val=self.slider_metric.value()/1000.0
    self.label_metric.setText('Metric (%0.3f): '%val)
    self.engine.metric_set( val  )

 def slider_aobleed_changed(self):
    self.engine.aobleed_set( self.slider_aobleed.value()/1000.0 ) # 0..0.050 in steps of 0.001

 def slider_aogain_changed(self):
    self.engine.aogain_set( self.slider_aogain.value()/100.0 )

 def spin_extent_changed(self):
    self.engine.extent_set( self.spin_extent.value() )

 def do_box_background(self):
    self.sockets.centroiding.send(b"K\x00" if self.chkBoxBackground.isChecked() else b"k\x00")

 def spin_edge_rings_changed(self):
    # New omits -> new reconstructor and Zernike fit; the engine reads boxes/omits on Snap
    self.engine.set_edge_rings( self.spin_edge_rings.value() )
    if not self.offline_only and not self.mode_offline:
        self.engine.mode_snap(reinit=False)

 def do_fit_valid_only(self):
    self.engine.fit_valid_only = self.chkFitValidOnly.isChecked()

 def spin_min_valid_changed(self):
    self.engine.min_valid_set( self.spin_min_valid.value() )

 def slider_aorate_changed(self):
    self.engine.aorate_set( self.slider_aorate.value() )
    
 def slider_defocus_changed(self):
     scaled = (self.slider_defocus.value()-1000)/200.0
     self.engine.defocus_set(scaled)

 def slider_dmfill_changed(self):
     scaled = self.slider_dmfill.value()/1000.0
     self.engine.dmfill_set(scaled)
     
 def slider_threshold_changed(self):
     scaled = self.slider_threshold.value()/100.0
     self.threshold_val.setValue(scaled)

 def slider_exposure_changed(self):
     scaled = 10**( float( self.slider_exposure.value())/CAM_EXPO_STEPS*np.log10(CAM_EXPO_MAX/CAM_EXPO_MIN)+np.log10(CAM_EXPO_MIN))
     self.exposure.blockSignals(True)
     self.exposure.setValue(scaled)
     self.exposure.blockSignals(False)
     self.exposure_set(scaled)

 def spin_exposure_changed(self):
     # Typed value is exact; slider just follows (log scale, coarse steps)
     expo = self.exposure.value()
     sliderval = round( (np.log10(expo) - np.log10(CAM_EXPO_MIN) ) / (np.log10(CAM_EXPO_MAX) - np.log10(CAM_EXPO_MIN) )  * CAM_EXPO_STEPS )
     self.slider_exposure.blockSignals(True)
     self.slider_exposure.setValue(sliderval)
     self.slider_exposure.blockSignals(False)
     self.exposure_set(expo)

 def exposure_set(self,expo):
     self.save_ui_state("exposure_ms", expo)
     msg=b"E=%f"%(expo*1000)
     self.sockets.camera.send( msg ) # Convert to usec

 def slider_gain_changed(self):
     scaled = self.slider_gain.value()/100.0*CAM_GAIN_MAX
     self.gain.setValue(scaled)
     msg=b"G=%f"%(scaled)
     self.sockets.camera.send( msg ) 

 def loop_changed(self,state):
     self.engine.loop_changed(self.chkLoop.isChecked() )  
     
 def flat_save(self):
     self.engine.flat_save()
     return
 def flat_do(self):
     self.engine.flat_do()
     self.static_clear()
     return
     
 def zero_do(self):
     self.engine.zero_do()
     self.static_clear()
     return
 
 def do_static(self):
    zs = np.zeros(65)
    zs[2:5] = [self.static2, self.static, self.static4]
    zs[11] = self.static12
    self.engine.apply_static_mirror(zs)
    

 @pyqtSlot(int, float)
 def set_static(self, which, incr):
     if which==3:
         self.static += incr
     elif which==2:
         self.static2 += incr
     elif which==4:
         self.static4 += incr
     elif which==12:
         self.static12 += incr
         
     self.do_static()

 @pyqtSlot()
 def do_loop_toggle(self):
    chkLoop.setChecked( not chkLoop.getChecked() )
 @pyqtSlot()
 def do_command_record(self):
    self.command_record = True #not self.command_record
    QTimer.singleShot(2000, self.do_command_record_off) # Set timer to turn off after two seconds
 
 def do_command_record_off(self):
     self.command_record = False
 
 def static_clear(self):
    self.static2=0
    self.static=0
    self.static4=0
    self.static12=0

 def offline_algorithm(self):
    self.mode_offline = self.chkOfflineAlgorithm.isChecked()

 def iterative_reset(self):
     self.engine.offline.offline_reset()

 def iterative_step(self):
    self.engine.offline.iterative_step_good()

 def iterative_run(self):
    self.engine.offline.iterative_run_good()

 def autoshift_search_boxes(self):
     self.engine.autoshift_search_boxes()

 def toggle_record(self):
    self.engine.comm.do_record_toggle( self.chkRecord.isChecked() )

 def toggle_record(self):
    self.engine.comm.do_record_toggle( self.chkRecord.isChecked() )

 def set_m(self, doit):
     if doit:
         self.m = round( self.engine.box_size_pixel )
     else:
         self.m=1
         
 def activate_metric(self):
    self.metric_active = self.chkActivateMetric.isChecked()

    # TODO: Don't allow subtract if it hasn't been set once
    if self.metric_active:
        self.sockets.centroiding.send(b"M\x00")
    else:
        self.sockets.centroiding.send(b"m\x00")
 
 def do_remove_tiptilt(self):
    if self.chkRemoveTipTilt.isChecked():
        self.sockets.centroiding.send(b"P\x00")
    else:
        self.sockets.centroiding.send(b"p\x00")

 def do_modal_edges(self):
    if self.chkModalEdges.isChecked():
        self.sockets.centroiding.send(b"O\x00")
    else:
        self.sockets.centroiding.send(b"o\x00")

 def set_defocus_pos0(self):
    self.defocus_pos0=self.slider_defocus.value()
 def set_defocus_pos1(self):
    self.defocus_pos1=self.slider_defocus.value()
    
 def do_ao_precondition(self):
    self.engine.ao_precondition = self.chkAOPrecondition.isChecked()

 def do_midi(self):
     # TODO: Remove?
     return
     
     if self.chkMidi.isChecked():
        self.midi1=midi.midi_control()
        self.midi1.init_midi(0)
     else:
        self.midi1.close()
        self.midi1 = None
         
 def sub_background(self):
    # TODO: Don't allow subtract if it hasn't been set once
    if (self.chkBackSubtract.isChecked()):
        self.sockets.centroiding.send(b"B\x00")
    else:
        self.sockets.centroiding.send(b"b\x00")
        
 def set_background_auto(self):
    mode1= scipy.stats.mode( self.engine.image_bytes.flatten() )
    print( mode1 )
    self.sockets.centroiding.send(b"s=%d"%mode1[0])
    
 def set_background(self):
    self.sockets.centroiding.send(b"S\x00")
 def replace_background(self):
    if (self.chkReplaceSubtract.isChecked()):
        self.sockets.centroiding.send(b"R\x00")
    else:
        self.sockets.centroiding.send(b"r\x00")

 def click_apply_threshold(self):
    if (self.chkApplyThreshold.isChecked()):
        self.sockets.centroiding.send(b"T%f\x00"%(self.slider_threshold.value()/100.0) )
    else:
        self.sockets.centroiding.send(b"t\x00")

 def move_center(self, dx, dy, m=1, do_update=True):
     
    if ( self.chkMoveTipTilt.isChecked() ):
        if (dx<0):
            self.sockets.centroiding.send(b"x-0.01\x00");
        if (dx>0):
            self.sockets.centroiding.send(b"x+0.01\x00");
        if (dy<0):
            self.sockets.centroiding.send(b"y-0.01\x00");
        if (dy>0):
            self.sockets.centroiding.send(b"y+0.01\x00");
        return;
            
    m = self.m
    self.cx += (dx * m)
    self.cy += (dy * m)
    if do_update:
        self.engine.move_searchboxes(dx*m, dy*m)

 def move_center_abs(self,x,y):
    self.cx = x
    self.cy = y

 def show_spot_pixmap(self):
    # Zoom the last spot image and show it, with the cursor's line profiles on top if on.
    # Also called on each mouse move, so the profiles follow the cursor between refreshes.
    if self.spot_pixmap_base is None:
        return
    pixmap = self.spot_pixmap_base
    if self.show_profiles and self.profile_xy is not None and self.spot_raw is not None:
        pixmap = pixmap.copy()
        self.draw_profiles(pixmap)
    # Smooth (bilinear) zoom: nearest-neighbour dropped whole rows/columns, so thin lines
    # vanished or doubled in a pattern every few boxes
    pixmap = pixmap.scaled(self.scales[self.scale_num], self.scales[self.scale_num], Qt.KeepAspectRatio,
                           Qt.SmoothTransformation)
    self.pixmap_label.setPixmap(pixmap)

 def draw_profiles(self, pixmap):
    # Red intensity profiles through the cursor: that row's rising from the cursor's y,
    # that column's extending right from the cursor's x.
    raw = self.spot_raw
    h, w = raw.shape[0], raw.shape[1]
    x, y = self.profile_xy
    x = min(max(int(x), 0), w-1)
    y = min(max(int(y), 0), h-1)
    amp = 0.15 * min(w, h) / 255.0 # Full scale (255) = 15% of the image
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(Qt.red, 2))
    row = raw[y, :].astype(float)
    col = raw[:, x].astype(float)
    painter.drawPolyline(QtGui.QPolygonF([QPointF(i, y - row[i]*amp) for i in range(w)]))
    painter.drawPolyline(QtGui.QPolygonF([QPointF(x + col[j]*amp, j) for j in range(h)]))
    painter.end()

 def spot_image_coords(self, pos):
    # Mouse position on the spot label -> image pixel (the zoomed pixmap is centred in the label)
    pm = self.pixmap_label.pixmap()
    if pm is None or pm.width() == 0 or self.spot_raw is None:
        return None
    ox = max(0, (self.pixmap_label.width() - pm.width()) / 2)
    oy = max(0, (self.pixmap_label.height() - pm.height()) / 2)
    x = (pos.x() - ox) / pm.width() * self.spot_raw.shape[1]
    y = (pos.y() - oy) / pm.height() * self.spot_raw.shape[0]
    if x < 0 or y < 0 or x >= self.spot_raw.shape[1] or y >= self.spot_raw.shape[0]:
        return None
    return x, y

 def spot_mouse_moved(self, event):
    if not self.show_profiles:
        return
    self.profile_xy = self.spot_image_coords(event.pos())
    self.show_spot_pixmap()

 def spot_mouse_left(self, event):
    if self.profile_xy is not None:
        self.profile_xy = None
        self.show_spot_pixmap()

 def button_clicked(self, event):
    # Get the geometry of the spot window
    geometry = self.pixmap_label.geometry()

    # Access position and size attributes
    x = geometry.x()
    y = geometry.y()
    width = geometry.width()
    height = geometry.height()
 
    # print("clicked:", event.pos() )
    x_scaled = event.pos().x() / width * self.image_pixels.shape[1]
    y_scaled = event.pos().y() / height * self.image_pixels.shape[0]
    print("scaled: x,y ", x_scaled, y_scaled, self.image_pixels.shape)


    if QApplication.keyboardModifiers() & Qt.ControlModifier:
        # Ctrl key is currently pressed
        self.sockets.centroiding.send(b"E%04d\n%04d"%(x_scaled,y_scaled) )
        return

    which_box = np.where(np.all(
        ( (self.engine.box_x-self.engine.box_size_pixel/2)<x_scaled,
          (self.engine.box_x+self.engine.box_size_pixel/2)>x_scaled,
          (self.engine.box_y-self.engine.box_size_pixel/2)<y_scaled,
          (self.engine.box_y+self.engine.box_size_pixel/2)>y_scaled,
         ), axis=0
    ))[0]

    if which_box.size==1:
        selected=which_box[0]
        if self.box_info==selected: # Already selected one. Toggle
            self.box_info=-1
        else:
            self.box_info=which_box[0]
            self.box_info_loc = (event.pos().x(), event.pos().y() )
    elif which_box.size>1:
        print( "Too many matches" )
    else :
        print( "No matches")
        self.box_info = -1

    return 

 def keyReleaseEvent(self, event):
    if event.key()==Qt.Key_Control:
        self.key_control = False 

 def do_keyboard_enable(self):
    for shortcut in self.shortcuts:
        shortcut.setEnabled(self.chkKeyboard.isChecked())

 def keyPressEvent(self, event):
    if not self.chkKeyboard.isChecked():
        return
    update_search_boxes=False
    if event.key()==ord('A'):
        self.set_display("draw_arrows", not self.draw_arrows)
    elif event.key()==ord('R'):
        self.set_display("draw_refs", not self.draw_refs)
    elif event.key()==ord('B'):
        self.set_display("draw_boxes", not self.draw_boxes)
    elif event.key()==ord('E'):
        self.set_display("draw_predicted", not self.draw_predicted)
    elif event.key()==ord('C'):
        self.set_display("draw_centroids", not self.draw_centroids)
    elif event.key()==ord('X'):
        self.set_display("draw_crosshair", not self.draw_crosshair)
    elif event.key()==ord('P'):
        self.set_display("draw_pupil", not self.draw_pupil)
    elif event.key()==ord('H'):
        self.bar_plot.clamp_current_ylim()
    elif event.key()==ord('+'):
        self.scale_num += 1
        if self.scale_num>len(self.scales):
         self.scale_num=self.scales
    elif event.key()==ord('-'):
        self.scale_num -= 1
        if self.scale_num<0:
         self.scale_num==0
    elif event.key()==ord('Q'):
        self.close()
    elif event.key()==Qt.Key_Control:
        self.key_control = True
    elif event.key()==Qt.Key_Left:
        self.move_center(-1,0,self.key_control)
    elif event.key()==Qt.Key_Right:
        self.move_center( 1,0,self.key_control)
    elif event.key()==Qt.Key_Up:
        self.cy -= 1 + 10 * self.key_control
        update_search_boxes=True
    elif event.key()==Qt.Key_Down:
        self.cy += 1 + 10 * self.key_control
        update_search_boxes=True
        
    elif event.key()==Qt.Key_7:
        self.engine.null_tip_tilt()
    elif event.key()==Qt.Key_0:
        self.engine.zero_do()
    elif event.key()==Qt.Key_9:
        self.engine.mode_snap()
        
    else:
        print( "Uknown Key:", event.key() )

    if update_search_boxes:
        self.engine.make_searchboxes(self.cx,self.cy)

        #if event.key() == QtCore.Qt.Key_Q:
        #elif event.key() == QtCore.Qt.Key_Enter:

 def mode_init(self):
    pupil_diam = float(self.line_pupil_diam.text() )
    self.engine.init_params( {'pupil_diam': pupil_diam})
    self.engine.make_searchboxes() #cx,cy,pupil_radius_pixel=self.size/2.0*1000/self.ccd_pixel)

    ##if self.sockets is None:
        #self.sockets = NextwaveSocketComm(self)
        #self.sockets.init()
    #self.engine.mode_init()
    #self.sockets.init()

 def mode_snap(self):
    self.engine.mode_snap()
 def mode_run(self):
    self.engine.mode_run(numruns=int(self.edit_num_runs.text()) )
 def mode_stop(self):
    self.engine.mode_stop()
    #self.sockets.camera.send(b"E=3.14")
    #self.engine.update_searchboxes()

 def reset_counts(self):
    self.engine.comm.zero_log_index()

 def export(self):
    default_filename="centroids.dat"
    filename, _ = QFileDialog.getSaveFileName(
        self, "Save centroids file", default_filename, "Centroids Files (*.dat)"
    )

    if filename:
      self.engine.export_centroids(filename)

 def export_all(self):
    self.engine.offline.export_all_zernikes()

 def reset_dock_layout(self):
    for dock in self.docks:
        dock.setFloating(False)
        dock.show()
    self.restoreState(self.default_dock_state, DOCK_STATE_VERSION)

 def save_dock_layout(self):
    if hasattr(self, "docks"):
        self.save_ui_state("dock_layout", bytes(self.saveState(DOCK_STATE_VERSION).toBase64()).decode())

 def send_heartbeat(self):
    try:
        self.engine.comm.send_heartbeat()
    except Exception as e: # Never let this take the UI down
        logging.getLogger("ui").warning("Heartbeat failed: %s", e)
        self.heartbeat_timer.stop()

 def close(self):
    self.save_dock_layout() # Panel arrangement for next time
    if not( self.midi1 is None):
        self.midi1.close()
        self.midi=None
    self.engine.send_quit() # Send stop command to engine
    self.app.exit()

 def closeEvent(self, event):
    self.close()

 def initEngine(self):
    self.engine.init()
    if not self.offline_only:
       self.engine.make_searchboxes(self.cx,self.cy)
       self.sockets = NextwaveSocketComm(self)
       self.engine.mode_init() # Needed to let the C engine run

#     self.reload_config() # Load last selected XML
#     #self.tabs.setCurrentIndex(2) # Doesn't allocate enough space: first tab is better

    #self.sockets.init() #Later


 """def offline_image_click(*arg, **kwargs):
   ui=arg[0]
   #print("Bar", arg, kwargs)
   lpos=arg[1].localPos()
   gpos=arg[1].globalPos()
   print(arg[1],lpos,gpos)
   ui.engine.offline_frame(ui.offline_curr)
 """

 def add_offline(self,buf_movie):
  self.offline_nframes = buf_movie.shape[0]
  self.offline_labels = [QLabel("Frame %02d"%n) for n in range(buf_movie.shape[0])]
  self.offline_checks = [QCheckBox() for n in range(buf_movie.shape[0])]

  # Clear current list (better in UI?)
  clear_widget_list(self.layout_off)

  for nf,frame in enumerate(buf_movie):
                pixmap_l = QLabel()
                #f1=np.array( np.log10(frame)/np.log10(255) * 255, dtype='uint8' )
                f1=frame
                qimage = QImage( f1, frame.shape[1], frame.shape[0], QImage.Format_Grayscale8)
                pixmap = QPixmap(qimage)
                pixmap = pixmap.scaled(200,200 , Qt.KeepAspectRatio) # TODO: Get size of widget
                pixmap_l.setPixmap(pixmap)

                if nf%4==0:
                 self.offline_checks[nf].setChecked(True)

                self.layout_off.addWidget(self.offline_labels[nf], nf, 0)
                self.layout_off.addWidget(self.offline_checks[nf], nf, 1)
                self.layout_off.addWidget(pixmap_l, nf, 2)

                #pixmap_l.mousePressEvent = self.offline_image_click 

  self.offline_curr=0
  self.engine.offline_frame(self.offline_curr)

# rpyc servic definition
# Doesn't let you access member variables, so seems kind of pointless
import rpyc
class MyService(rpyc.Service):
    def exposed_get_nextwave(self):
        return self.win

def start_backdoor(win):
    # start the rpyc server
    from rpyc.utils.server import ThreadedServer
    from threading import Thread
    server = ThreadedServer(MyService, port = 12345)
    MyService.win = win
    t = Thread(target = server.start)
    t.daemon = True
    t.start()

def main():
  if USE_JOYSTICK:    
      num = joystickapi.joyGetNumDevs()
      ret, caps, startinfo = False, None, None
      for idj in range(num*0):
        ret, caps = joystickapi.joyGetDevCaps(id)
        if ret:
            print("gamepad detected: " + caps.szPname)
            print("ID: " + idj)
            ret, startinfo = joystickapi.joyGetPosEx(id)
            break
        else:
          print("no gamepad detected")
      
  app = QApplication(sys.argv)
  win = NextWaveMainWindow()
  win.app = app

  win.load_ui_state() # Before params_json: settings tree defaults come from it
  win.params_json()
  win.reload_config() # Read from XML file
  win.initEngine()
  win.initUI()

  #keybinder.init()
  #keybinder.register_hotkey(win, "Ctrl+A", win.mode_snap)  

  if not win.offline_only:
      win.sockets.init()
      win.send_mirror_serial() # The Alpao plugin opens the mirror named in the XML
      win.heartbeat_timer.start(500)
        
  # Set defaults: TODO: pull from XML
  win.slider_defocus.setValue(1000)
  win.remember_widget(win.slider_aogain, "ao_gain", win.slider_aogain_changed, 50)
  win.remember_widget(win.slider_aobleed, "ao_bleed", win.slider_aobleed_changed, 0)
  win.remember_widget(win.slider_aorate, "ao_delay", win.slider_aorate_changed)
  win.remember_widget(win.spin_extent, "centroid_extent", win.spin_extent_changed, 5)
  win.remember_widget(win.chkBoxBackground, "box_background", win.do_box_background, True)
  win.remember_widget(win.spin_min_valid, "min_valid_percent", win.spin_min_valid_changed, 50)
  win.remember_widget(win.chkFitValidOnly, "fit_valid_only", win.do_fit_valid_only, True)
  win.remember_widget(win.spin_edge_rings, "edge_rings", win.spin_edge_rings_changed, 1)
  win.restore_display_toggles()
  win.remember_widget(win.slider_metric, "metric_threshold", win.slider_metric_changed, 200)
  win.remember_widget(win.chkActivateMetric, "metric_active", win.activate_metric)
  win.remember_widget(win.chkKeyboard, "keyboard_enabled", win.do_keyboard_enable, True)
  for key, chk in win.rms_history.chks.items(): # RMS history: which series are shown
      win.remember_widget(chk, "rms_show_" + key, win.rms_history.redraw)
  win.remember_widget(win.slider_gain, "camera_gain", win.slider_gain_changed)
  win.slider_dmfill.setValue(1000)
  
  expo=win.ui_state.get("exposure_ms", win.get_param_xml("CAMERA1_CameraExposure"))
  win.exposure.blockSignals(True)
  win.exposure.setValue(expo)
  win.exposure.blockSignals(False)
  win.spin_exposure_changed() # Explicit: setValue doesn't signal if unchanged
#  print( expo, sliderval )
  
  win.signal_static_set.connect(win.set_static)
  win.signal_zero.connect(win.zero_do)
  win.signal_loop_toggle.connect(win.do_loop_toggle)
  win.signal_command_record.connect(win.do_command_record)
  start_backdoor(win)

  sys.exit(app.exec_())


if __name__=="__main__":
  import nwpaths
  if len(sys.argv)>1:
      nwpaths.set_config_dir(sys.argv[1])
  import nwlog
  nwlog.setup("ui") # Console + output/logs/ui_<date>_<time>.log, see nwlog.py
  main()
