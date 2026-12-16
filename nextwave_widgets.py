from PyQt5.QtWidgets import (QMainWindow, QLabel, QSizePolicy, QApplication, QPushButton,
                             QHBoxLayout, QVBoxLayout, QGridLayout, QScrollArea,
                             QWidget, QGroupBox, QTabWidget, QTextEdit, QSpinBox, QDoubleSpinBox, QSlider,
                             QFileDialog, QCheckBox, QDialog, QFormLayout, QDialogButtonBox, QLineEdit)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QFont
from PyQt5.QtCore import Qt, QTimer, QEvent, QLineF, QPointF, pyqtSignal 
import PyQt5.QtGui as QtGui
import PyQt5.QtCore as QtCore

#from PyQt5 import QtCore, QtWidgets

#from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QVBoxLayout


import pyqtgraph as pg
from pyqtgraph.parametertree import Parameter, ParameterTree

import numpy as np
import sys
import os
import json

import matplotlib.cm as cmap

import zernike_functions

from nextwave_code import NextwaveEngineComm
from nextwave_sockets import NextwaveSocketComm

from threading import Thread

import xml.etree.ElementTree as ET

NUM_ZERN_DIALOG=20 # TODO

class ZernikeDialog(QDialog):
    def createFormGroupBox(self,titl):
        formGroupBox = QGroupBox(titl)
        #layout = QFormLayout()
        layout = QGridLayout()
        self.lines = [QLineEdit() for n in np.arange(NUM_ZERN_DIALOG)]
        self.chks = [QCheckBox() for n in np.arange(NUM_ZERN_DIALOG)]
        self.chk0 = QCheckBox()
        self.chk0.stateChanged.connect(self.chk0_changed)
        self.chk0.setChecked(True)

        layout.addWidget(self.chk0, 0, 1)
        for nZernike,le in enumerate(self.lines):
            #chk = QCsjeckBox()
            #layout.addRow(QLabel("Z%2d"%(nZernike)) , le)
            layout.addWidget(QLabel("Z%2d"%(nZernike+1)), nZernike+1, 0) #, le)
            layout.addWidget(QLabel("%+0.2f"%self.ui_parent.engine.zernikes[nZernike]), nZernike+1, 1) #, le)

            if nZernike>=2:
                layout.addWidget(self.chks[nZernike], nZernike+1, 2)
                layout.addWidget(self.lines[nZernike], nZernike+1, 3)

            self.chks[nZernike].setChecked(True)

        btnR = QPushButton("\u2192") # r
        layout.addWidget(btnR,0,2)
        btnR.clicked.connect(self.use_current )

        btnReset = QPushButton("\u21ba") # reset spinning arrow
        #btnReset = QPushButton("\u1f5d1") # trash can.. doesn't work
        layout.addWidget(btnReset,0,3)
        btnReset.clicked.connect(self.reset )

        formGroupBox.setLayout(layout)
        return formGroupBox

    def use_current(self):
        for nZernike,le in enumerate(self.lines):
            le.setText("%f"%self.ui_parent.engine.zernikes[nZernike])

    def reset(self):
        for nZernike,le in enumerate(self.lines):
            le.setText("")

    def chk0_changed(self):
        print(self.ui_parent.engine.zernikes[4] )

    def mycall(self):
        zs = [str( l1.text()) for l1 in self.lines]
        zs = [0 if z1=='' else float(z1) for z1 in zs]
        self.callback(zs)

    def handleClick(self,button):
        role=self.buttonBox.buttonRole(button)
        if role==QDialogButtonBox.ApplyRole:
            self.mycall()

    def __init__(self,titl,callback,ui_parent):
        super().__init__()
        self.setWindowTitle(titl)
        self.ui_parent = ui_parent
        self.callback = callback
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Apply) # | QDialogButtonBox.Cancel)
        self.buttonBox.clicked.connect(self.handleClick) #lambda: self.mycall(callback) )
        #self.buttonBox.setWindowModality(Qt.ApplicationModal) # By default is modeless... better?

        mainLayout = QVBoxLayout()
        mainLayout.addWidget(self.createFormGroupBox(titl))
        mainLayout.addWidget(self.buttonBox)
        self.setLayout(mainLayout)

        # ZOOM box
class BoxInfoDialog(QDialog):
    def __init__(self,titl,ui_parent):
        super().__init__(ui_parent)
        #self.setWindowFlag(Qt.FramelessWindowHint) 
        #self.setWindowTitle(titl)
        self.ui_parent = ui_parent
        self.engine = ui_parent.engine
        
        layout=QVBoxLayout()
        self.text_num = QLabel()
        layout.addWidget(self.text_num)
        self.text_box = QLabel()
        layout.addWidget(self.text_box)
        self.text_centroid = QLabel()
        layout.addWidget(self.text_centroid)
        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)
        self.image_label=image_label
        layout.addWidget(self.image_label)
        self.setLayout(layout)

    def set_box(self,n,box_pix, cent_x, cent_y, centroid_x_abs,centroid_y_abs, box_x,box_y):
        line1="n=%d"%n
        try:
            line1 += "(%f)"%self.ui_parent.engine.box_metrics[n]
        except:
            pass
        try:
            
            line1 += "(V=%f) (M=%f)"%(
                self.ui_parent.engine.centroid_valid[n],self.ui_parent.engine.centroid_metric[n] )
        except:
            pass
        self.text_num.setText(line1)
        self.text_box.setText("box center=(%0.3f,%0.3f)"%(box_x,box_y))
        self.text_centroid.setText("centroid=(%0.3f,%0.3f)\n{%+0.3f,%+0.3f}\ndx,dy={%+0.3f,%+0.3f}dif={%+0.3f,%+0.3f}"%(
            centroid_x_abs,centroid_y_abs,
            centroid_x_abs - self.engine.ref_x[n], centroid_y_abs - self.engine.ref_y[n],
            self.engine.centroids_delta_x[n], self.engine.centroids_delta_y[n],
            centroid_x_abs - self.engine.ref_x[n]-self.engine.centroids_delta_x[n],
            centroid_y_abs - self.engine.ref_y[n]-self.engine.centroids_delta_y[n]
            ))
        self.box_pix=box_pix
        self.cent_x=cent_x
        self.cent_y=cent_y
        self.nbox = n

    def update_ui(self):
        self.image_label.resize(200,200)
        bits=self.box_pix
        totalBytes = bits.nbytes
        width=bits.shape[1]
        height=bits.shape[0]
        bytesPerLine = int(totalBytes/height)
        qimage = QImage(bits,width,height,bytesPerLine,QImage.Format_Indexed8)

        pixmap = QPixmap(qimage)

        painter = QPainter()
        painter.begin(pixmap)

        pen = QPen(Qt.red, 1.0)
        painter.setPen(pen)
        points=[QPointF(self.cent_x,self.cent_y)]
        painter.drawPoints(points)
        
        if self.ui_parent.draw_refs and self.ui_parent.engine.num_boxes>0: # and self.engine.mode>1:
            pen = QPen(Qt.green, 1.0)
            painter.setPen(pen)
            points_ref=[QPointF(self.ui_parent.engine.ref_x[n],
                self.ui_parent.engine.ref_y[n]) for n in [self.nbox] ]
            painter.drawPoints(points_ref)
            
        if self.ui_parent.draw_predicted: 
            pen2 = QPen(Qt.green, 1.0)
            painter.setPen(pen2)
            points_centroids=[QPointF(
                self.ui_parent.engine.offline.est_x[n],
                self.ui_parent.engine.offline.est_y[n])
                              for n in np.arange(self.ui_parent.engine.num_boxes)]
            painter.drawPoints(points_centroids)

        painter.end()
        pixmap = pixmap.scaled(200,200,Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.ui_parent.box_info = -1
        
    def event(self, event): 
        if event.type() == QtCore.QEvent.EnterWhatsThisMode:
            self.ui_parent.engine.omits[self.nbox] = not ( self.ui_parent.engine.omits[self.nbox] )
            print( "Omit: %d",self.nbox);
            return True
        return QDialog.event(self, event)
    
COLOR_INDICATOR_VAL=0.05

def actuator_color(nval):
        if 0<nval<128*COLOR_INDICATOR_VAL:
            colr=QtGui.qRgb(255-nval,0,0)
        elif nval>(256-128*COLOR_INDICATOR_VAL ): # TODO check this
            colr=QtGui.qRgb(0,nval,0)
        else:
            colr=QtGui.qRgb(nval,nval,nval) # Middle values are gray
        return colr

class ActuatorPlot(QLabel):
    def __init__(self, ui_parent, *args, **kwargs):
        super().__init__(*args, **kwargs)

        #self.setGeometry(QtCore.QRect(0,0,spectroWidth,spectroHeight))
        self.ui_parent = ui_parent
        #self.pixmap = QPixmap(11,11)
        #self.bits=np.random.normal(size=(11,11))*32+128
        self.bits=np.zeros( (11,11), dtype='uint8')
        #self.qi = QImage(self.bits*0,self.bits.shape[0],self.bits.shape[1],QImage.Format_Indexed8)

        self.map_rows=(list(range(3,8))+list(range(2,9))+list(range(1,10))+list(range(0,11))*5+
                       list(range(1,10)) + list(range(2,9)) + list(range(3,8)) )

        self.map_cols=[0]*5+[1]*7+[2]*9+[3]*11+[4]*11+[5]*11+[6]*11+[7]*11+[8]*9+[9]*7+[10]*5

        self.act_colors = [actuator_color(nwhich) for nwhich in np.arange(256)]

        # The pixmap is redrawn at the label's size. Without this, the label's minimum size
        # follows the last pixmap, so the window can grow but never shrink again.
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(100, 100)
        self.setAlignment(Qt.AlignCenter)

    def set_colors(self,widg):
        #https://het.as.utexas.edu/HET/Software/html/qimage.html#image-transformations
        #https://stackoverflow.com/questions/35382088/qimage-custom-indexed-colors-using-setcolortable
        [widg.setColor(n, self.act_colors[n]) for n in np.arange(256)]

    ''' Didn't work: not sure why
        def button_clicked(self, event):
            print("clicked:", event.pos() )
            # Get the geometry of the spot window
            geometry = self.pixmap1.geometry()

            # Access position and size attributes
            x = geometry.x()
            y = geometry.y()
            width = geometry.width()
            height = geometry.height()
         
            x_scaled = event.pos().x() / width #* self.image_pixels.shape[1]
            y_scaled = event.pos().y() / height #* self.image_pixels.shape[0]
            print("scaled: x,y ", x_scaled, y_scaled)
'''        
        
    def paintEvent_manual(self): #, p, *args):
        #mirror_vals=np.array(np.random.normal(size=(97)) )
        #mirror_vals=np.linspace(-0.99,0.99,97)
        mirror_vals = getattr(self.ui_parent.engine.comm, "mirror_voltages", None)
        if mirror_vals is None:
            return # Not received from the engine yet (first moments after startup)
        self.bits[ self.map_cols,self.map_rows] = mirror_vals * 128 + 128
        #for y in np.arange(11):
            #for x in np.arange(11):
                #self.bits[y,x]=int(x*(256/11) )
        #self.bits = np.random.normal( size=(11,11))*32+128
        #np.savetxt("/tmp/bits.txt", self.bits)
        # calculate the total number of bytes in the frame 
        width=self.bits.shape[0]
        height=self.bits.shape[1]
        totalBytes = self.bits.nbytes
        bytesPerLine = int(totalBytes/height)

        # Needed to fix skew problem.
        #https://stackoverflow.com/questions/41596940/qimage-skews-some-images-but-not-others

        #image = QImage(bits, width, height, bytesPerLine, QImage.Format_Grayscale8)
        #self.imageLabel.setPixmap(QPixmap.fromImage(image))
        #self.set_colors(self.qi)

        self.qi = QImage(self.bits,width,height,bytesPerLine,QImage.Format_Indexed8)
        self.qi.setColorTable(self.act_colors)
        self.pixmap1 = QPixmap.fromImage(self.qi).scaled(self.height(),self.width(),Qt.KeepAspectRatio)
        self.setPixmap( self.pixmap1 )
        #self.pixmap1.mousePressEvent = self.button_clicked # Didn't work

        #qp = QPainter(self.qi)
        #qp.setBrush(br)
        #qp.setPen(QtGui.QColor(200,0,0)) 
        #qp.setBrush(QtGui.QColor(200,0,0)) 
        #qp.drawRect(10, 10, 30,30)
        #qp.end()
        #pixmap = QPixmap(self.qi)
        #pixmap = pixmap.scaled(self.height(),self.width(),Qt.KeepAspectRatio)
        #self.setPixmap(pixmap)

class MyBarWidget(pg.PlotWidget):

    sigMouseClicked = pyqtSignal(object) # add our custom signal

    def __init__(self, *args, **kwargs):
        super(MyBarWidget, self).__init__(*args, **kwargs)
        self.terms_expanded=False
        self.ylim_manual = None
        #self.setToolTip('This is a tooltip YO.')
        self.installEventFilter(self)

    def mousePressEvent(self, ev):
        super().mousePressEvent(ev)
        self.sigMouseClicked.emit(ev)
        print(ev, ev.pos() )
        print( self.getViewBox().viewRange() )
        if ev.button()==Qt.LeftButton:
            if (self.getViewBox().boundingRect().right() - self.getViewBox().mapFromScene(ev.pos()).x())<20:
                self.terms_expanded = not( self.terms_expanded )

    def eventFilter(self, obj, event):
        if event.type() == QEvent.ToolTip:
            pos_plot = self.getViewBox().mapSceneToView(event.pos())
            bar_which = round(pos_plot.x())
            zernike_val = self.app.engine.zernikes[bar_which-1]
            self.setToolTip("Z%d=%+0.3f"%(bar_which,zernike_val) )

        return super(MyBarWidget, self).eventFilter(obj, event)

    def clamp_current_ylim(self):
        """H key: toggle the Y lock."""
        self.make_lock_widget()
        self.chkLock.toggle()

    # Y range lock: unlocked, the Y axis autoscales as before and the slider just shows ±|largest bar|;
    # locked (tick, H, or move the slider), the axis stays at the slider's ±value
    LIM_MIN, LIM_MAX, SLIDER_STEPS = 0.001, 10.0, 400 # Microns, log slider

    def make_lock_widget(self):
        """The lock checkbox, vertical slider and value, to put on the plot's left."""
        if hasattr(self, "lock_widget"):
            return self.lock_widget
        w = QWidget()
        col = QVBoxLayout(w)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        self.lbl_lim = QLabel()
        self.lbl_lim.setAlignment(Qt.AlignHCenter)
        col.addWidget(self.lbl_lim)
        self.slider = QSlider(Qt.Vertical)
        self.slider.setRange(0, self.SLIDER_STEPS)
        self.slider.setToolTip("Zernike Y range (µm); moving it locks the range")
        self.slider.valueChanged.connect(self.slider_moved)
        col.addWidget(self.slider, 1, Qt.AlignHCenter)
        self.chkLock = QCheckBox("🔒")
        self.chkLock.setToolTip("Lock the Zernike Y range at ± the slider's value (H)")
        self.chkLock.toggled.connect(self.lock_toggled)
        col.addWidget(self.chkLock, 0, Qt.AlignHCenter)
        self.auto_lim = 1.0
        self.lock_value = 1.0
        self._setting_slider = False
        self.show_lim(self.auto_lim)
        self.lock_widget = w
        return w

    def lim_to_slider(self, lim):
        f = np.log(np.clip(lim, self.LIM_MIN, self.LIM_MAX)/self.LIM_MIN) / np.log(self.LIM_MAX/self.LIM_MIN)
        return int(round(f*self.SLIDER_STEPS))

    def slider_to_lim(self, v):
        return self.LIM_MIN * (self.LIM_MAX/self.LIM_MIN)**(v/self.SLIDER_STEPS)

    def show_lim(self, lim):
        self._setting_slider = True
        self.slider.setValue(self.lim_to_slider(lim))
        self._setting_slider = False
        self.lbl_lim.setText("±%.3g" % lim)

    def slider_moved(self, v):
        if self._setting_slider:
            return
        self.lock_value = self.slider_to_lim(v)
        self.lbl_lim.setText("±%.3g" % self.lock_value)
        self.chkLock.blockSignals(True) # Moving the slider locks at its value
        self.chkLock.setChecked(True)
        self.chkLock.blockSignals(False)
        self.apply_ylim()

    def lock_toggled(self, locked):
        if locked:
            # Freeze what is on screen now (the autoscaled range, made symmetric)
            ymin, ymax = self.viewRange()[1]
            self.lock_value = float(np.clip(max(abs(ymin), abs(ymax)), self.LIM_MIN, self.LIM_MAX))
            self.show_lim(self.lock_value)
        self.apply_ylim()

    def apply_ylim(self, auto_lim=None):
        """Call after drawing the bars; auto_lim = largest |bar| drawn."""
        self.make_lock_widget()
        if auto_lim is not None and np.isfinite(auto_lim):
            self.auto_lim = auto_lim
        if self.chkLock.isChecked():
            self.enableAutoRange(axis='y', enable=False)
            self.setYRange(-self.lock_value, self.lock_value, padding=0)
        else:
            self.enableAutoRange(axis='y', enable=True)
            self.show_lim(self.auto_lim)

import matplotlib
matplotlib.use('Qt5Agg') # TODO: Better/more central place for ?
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

class WavefrontMap(QWidget):
    """Wavefront over the pupil, rebuilt from the measured Zernikes (OSA, microns).
    Drawn as seen on the spots image: x to the right, y up."""
    NPIX = 81 # Grid across the pupil
    LIM_MIN, LIM_MAX, SLIDER_STEPS = 0.01, 10.0, 300 # Colour lock range (microns), log slider

    def __init__(self, ui_parent, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ui = ui_parent
        self.basis, self.inside = zernike_functions.wavefront_basis(self.NPIX)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # Title and options on one row, to keep the widget short
        row = QHBoxLayout()
        self.label = QLabel("Wavefront")
        row.addWidget(self.label, 1)
        self.chkTilt = QCheckBox("No tilt")
        self.chkTilt.setToolTip("Remove tip/tilt (OSA 1, 2)")
        self.chkTilt.setChecked(True)
        self.chkTilt.stateChanged.connect(self.redraw)
        row.addWidget(self.chkTilt)
        self.chkDefocus = QCheckBox("No defocus")
        self.chkDefocus.setToolTip("Remove defocus (OSA 4)")
        self.chkDefocus.stateChanged.connect(self.redraw)
        row.addWidget(self.chkDefocus)
        layout.addLayout(row)

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground(None)
        self.glw.ci.layout.setContentsMargins(0, 0, 0, 0)
        self.glw.ci.layout.setSpacing(0)
        self.view = self.glw.addViewBox(lockAspect=True, enableMouse=False)
        self.view.invertY(False)
        self.image = pg.ImageItem(axisOrder='col-major')
        self.view.addItem(self.image)
        # Pupil edge
        t = np.linspace(0, 2*np.pi, 200)
        half = self.NPIX/2.0
        self.view.addItem(pg.PlotCurveItem(half + half*np.cos(t), half + half*np.sin(t),
                                           pen=pg.mkPen((128,128,128), width=1)))
        self.view.disableAutoRange()
        self.view.setRange(xRange=(0, self.NPIX), yRange=(0, self.NPIX), padding=0.02)
        # Thin horizontal colour scale under the map
        self.glw.nextRow()
        self.colorbar = pg.ColorBarItem(values=(-1, 1), colorMap=pg.colormap.get('CET-D1'),
                                        interactive=False, width=8, orientation='horizontal')
        self.colorbar.setImageItem(self.image)
        self.glw.addItem(self.colorbar)
        layout.addWidget(self.glw, 1)

        # Colour range lock: unlocked, the scale follows the data (±max) and the slider just shows
        # it; locked (tick, or move the slider), the scale stays at the slider's ±value
        row2 = QHBoxLayout()
        self.chkLock = QCheckBox("🔒 Lock ±")
        self.chkLock.setToolTip("Keep the colour scale fixed (set it with the slider)")
        self.chkLock.toggled.connect(self.lock_toggled)
        row2.addWidget(self.chkLock)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.SLIDER_STEPS) # Log scale, LIM_MIN..LIM_MAX
        self.slider.setToolTip("Colour scale limit (µm); moving it locks the scale")
        self.slider.valueChanged.connect(self.slider_moved)
        row2.addWidget(self.slider, 1)
        self.lbl_lim = QLabel()
        self.lbl_lim.setMinimumWidth(QtGui.QFontMetrics(self.lbl_lim.font()).width("± 10.00 µm "))
        row2.addWidget(self.lbl_lim)
        layout.addLayout(row2)
        self.auto_lim = 1.0
        self.lock_value = 1.0
        self._setting_slider = False
        self.show_lim(self.auto_lim)

        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.zernikes = None

    def resizeEvent(self, event):
        # Keep it about square: no taller than it is wide (leaves room for the DM plot)
        self.setMaximumHeight(max(150, self.width()))
        super().resizeEvent(event)

    def sizeHint(self):
        return QtCore.QSize(300, 300)

    def lim_to_slider(self, lim):
        f = np.log(np.clip(lim, self.LIM_MIN, self.LIM_MAX)/self.LIM_MIN) / np.log(self.LIM_MAX/self.LIM_MIN)
        return int(round(f*self.SLIDER_STEPS))

    def slider_to_lim(self, v):
        return self.LIM_MIN * (self.LIM_MAX/self.LIM_MIN)**(v/self.SLIDER_STEPS)

    def locked_lim(self):
        return self.lock_value

    def show_lim(self, lim):
        """Put lim on the slider and label without it counting as a user move."""
        self._setting_slider = True
        self.slider.setValue(self.lim_to_slider(lim))
        self._setting_slider = False
        self.lbl_lim.setText("± %.2f µm" % lim)

    def slider_moved(self, v):
        if self._setting_slider:
            return
        self.lock_value = self.slider_to_lim(v)
        self.lbl_lim.setText("± %.2f µm" % self.lock_value)
        self.chkLock.blockSignals(True) # Moving the slider locks at the slider's value
        self.chkLock.setChecked(True)
        self.chkLock.blockSignals(False)
        self.redraw()

    def lock_toggled(self, locked):
        if locked:
            self.lock_value = self.auto_lim # Freeze the current scale exactly
            self.show_lim(self.lock_value)
        self.redraw()

    def set_zernikes(self, zernikes):
        if zernikes is None or len(zernikes) == 0:
            return
        self.zernikes = np.array(zernikes, dtype=float)
        self.redraw()

    def wavefront(self, zernikes):
        """The wavefront grid (NPIX x NPIX, microns) for these Zernikes, with this panel's
        "No tilt" / "No defocus" options applied."""
        z = np.nan_to_num(np.array(zernikes, dtype=float)[:self.basis.shape[0]])
        if self.chkTilt.isChecked():
            z[0:2] = 0 # OSA j=1,2
        if self.chkDefocus.isChecked() and len(z) > 3:
            z[3] = 0   # OSA j=4
        return (z @ self.basis[:len(z)]).reshape(self.NPIX, self.NPIX)

    def rms_of(self, zernikes):
        """RMS (microns, piston removed) of the wavefront as this panel shows it."""
        vals = self.wavefront(zernikes)[self.inside]
        return float(np.sqrt(np.mean((vals - np.mean(vals))**2)))

    def rms_at(self, zernikes, x, y):
        """RMS (microns, piston removed) of the same wavefront (same No tilt / No defocus options),
        sampled only at the points x, y (unit pupil, y up), e.g. the centres of the valid boxes."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) < 2:
            return np.nan
        z = np.nan_to_num(np.array(zernikes, dtype=float)[:self.basis.shape[0]])
        if self.chkTilt.isChecked():
            z[0:2] = 0
        if self.chkDefocus.isChecked() and len(z) > 3:
            z[3] = 0
        key = (len(z), x.tobytes(), y.tobytes())
        if key != getattr(self, "_pts_key", None): # Basis at the points; boxes rarely move
            self._pts_basis = np.array([zernike_functions.zernike_osa(k + 1, x, y) for k in range(len(z))])
            self._pts_key = key
        vals = z @ self._pts_basis
        return float(np.sqrt(np.mean((vals - np.mean(vals))**2)))

    def redraw(self):
        if self.zernikes is None:
            return
        w = self.wavefront(self.zernikes)
        vals = w[self.inside]
        vals = vals - np.mean(vals) # No piston
        w = w - np.mean(w[self.inside])
        w[~self.inside] = np.nan
        rms = np.sqrt(np.mean(vals**2))
        pv = np.max(vals) - np.min(vals)
        self.auto_lim = max(np.max(np.abs(vals)), 1e-3)
        if self.chkLock.isChecked():
            lim = self.locked_lim()
        else:
            lim = self.auto_lim
            self.show_lim(lim)
        # Grid row 0 is the top; ImageItem (col-major) wants [x, y] with y going up
        self.image.setImage(w[::-1, :].T, autoLevels=False)
        self.colorbar.setLevels((-lim, lim))
        self.label.setText("Wavefront (µm): RMS %.3f, P-V %.3f" % (rms, pv))


class PlainLogAxis(pg.AxisItem):
    """Log-scale axis labelled with plain numbers (1, 10, 200, 5000) instead of 10^x."""
    def logTickStrings(self, values, scale, spacing):
        out = []
        for v in values:
            x = 10 ** (v * scale) if np.isfinite(v) else np.nan
            if not np.isfinite(x):
                out.append("")
            elif x >= 10:
                out.append("{:,.0f}".format(x))
            else:
                out.append("{:.3g}".format(x))
        return out


class ConditionPlot(QWidget):
    """Singular values of the influence matrix as s[0]/s (condition number by mode count),
    with the number of modes in use marked. Redrawn when the matrix is rebuilt."""
    FIRST_MODE_SHOWN = 21 # Modes 1-20 are always well conditioned: leave them out so the rest is readable
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.label = QLabel("Condition #: (rebuild the matrix)")
        layout.addWidget(self.label)
        self.plot = pg.PlotWidget(axisItems={'left': PlainLogAxis(orientation='left')})
        self.plot.setBackground(None)
        self.plot.setLogMode(x=False, y=True)
        self.plot.setLabel('bottom', 'Modes')
        self.plot.setLabel('left', 's₀/s')
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.plot.plot([], [], pen=pg.mkPen((40,90,200), width=1.5),
                                    symbol='o', symbolSize=4, symbolBrush=(40,90,200), symbolPen=None)
        self.modes_line = pg.InfiniteLine(angle=90, pen=pg.mkPen((220,40,40), width=1.5))
        self.plot.addItem(self.modes_line)
        layout.addWidget(self.plot, 1)

    def sizeHint(self):
        return QtCore.QSize(300, 220)

    def set_singular_values(self, s, modes, note=""):
        """s: singular values of the influence matrix. note: e.g. "Tikhonov α=0.01" (the
        reconstructor then weights modes smoothly rather than cutting at `modes`)."""
        s = np.asarray(s, dtype=float)
        s = s[s > 1e-10]
        if len(s) == 0:
            return
        ratio = s[0] / s
        modes_x = np.arange(len(s)) + 1
        shown = modes_x >= self.FIRST_MODE_SHOWN
        if not np.any(shown):
            shown[:] = True
        self.curve.setData(modes_x[shown], ratio[shown]) # Axes autoscale to what's shown
        self.modes_line.setValue(modes)
        cond = ratio[min(modes, len(s)) - 1]
        text = "Condition #: %.1f with %d of %d modes" % (cond, modes, len(s))
        if note:
            text += " (%s)" % note
        self.label.setText(text)


class RMSHistory(QWidget):
    """Wavefront RMS over time (microns), one point per new set of Zernikes; x is seconds before
    now. Series (checkboxes pick which are shown):
      All:  RMS from OSA j=3 on (tilt excluded)
      LO:   low order, OSA j=3-5 (astigmatism and defocus)
      HO:   higher order, OSA j=6 on
      WF:   RMS of the wavefront panel's map (follows its "No tilt" / "No defocus" options)
      WF valid: the same wavefront, sampled only at the valid boxes' centres"""
    MAX_POINTS = 50000 # ~2.7 h at 5 updates/s
    # key, legend name, tooltip, colour, shown by default
    SERIES = [
        ("all", "All", "RMS from OSA j=3 on (tilt excluded)", (40, 90, 200), True),
        ("lo",  "LO",  "Low order: OSA j=3-5 (astigmatism, defocus)", (40, 160, 70), False),
        ("ho",  "HO",  "Higher order: OSA j=6 on", (220, 120, 20), True),
        ("wf",  "WF",  "RMS of the wavefront map (with its No tilt / No defocus options)", (150, 60, 170), False),
        ("wfv", "WF valid", "RMS of the same wavefront, taken only at the centres of the valid "
                "(spot found, not left out) boxes", (200, 50, 90), False),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import collections, time
        self._time = time
        self.t = collections.deque(maxlen=self.MAX_POINTS)
        self.data = {key: collections.deque(maxlen=self.MAX_POINTS) for key, *_ in self.SERIES}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QHBoxLayout()
        self.label = QLabel("RMS (µm)")
        row.addWidget(self.label, 1)
        row.addWidget(QLabel("Last"))
        self.spin_window = QSpinBox()
        self.spin_window.setRange(5, 7200)
        self.spin_window.setValue(60)
        self.spin_window.setSuffix(" s")
        self.spin_window.valueChanged.connect(self.redraw)
        row.addWidget(self.spin_window)
        btn = QPushButton("Clear")
        btn.clicked.connect(self.clear)
        row.addWidget(btn)
        layout.addLayout(row)

        # Which series to show
        row_chk = QHBoxLayout()
        row_chk.addWidget(QLabel("Show:"))
        self.chks = {}
        for key, name, tip, color, default in self.SERIES:
            chk = QCheckBox(name)
            chk.setToolTip(tip)
            chk.setChecked(default)
            chk.setStyleSheet("QCheckBox { color: rgb(%d,%d,%d); }" % color)
            chk.stateChanged.connect(self.redraw)
            row_chk.addWidget(chk)
            self.chks[key] = chk
        row_chk.addStretch(1)
        layout.addLayout(row_chk)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(None)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel('bottom', 'Seconds ago')
        self.plot.setLabel('left', 'µm')
        self.plot.addLegend(offset=(5, 5))
        self.curves = {key: self.plot.plot([], [], pen=pg.mkPen(color, width=1.5), name=name)
                       for key, name, tip, color, default in self.SERIES}
        layout.addWidget(self.plot, 1)

    def sizeHint(self):
        return QtCore.QSize(300, 220)

    def add(self, **values):
        """add(all=..., lo=..., ho=..., wf=...). A missing or non-finite value is stored as NaN
        (a gap in that line)."""
        if not any(np.isfinite(values.get(key, np.nan)) for key in self.data):
            return
        self.t.append(self._time.monotonic())
        for key, dq in self.data.items():
            v = values.get(key, np.nan)
            dq.append(float(v) if v is not None else np.nan)
        if self.isVisible():
            self.redraw()

    def clear(self):
        self.t.clear()
        for dq in self.data.values():
            dq.clear()
        self.redraw()

    def redraw(self):
        window = self.spin_window.value()
        if len(self.t) == 0:
            for curve in self.curves.values():
                curve.setData([], [])
            self.label.setText("RMS (µm)")
            return
        t = np.fromiter(self.t, float)
        keep = t >= t[-1] - window
        x = t[keep] - self._time.monotonic()
        parts = []
        for key, name, tip, color, default in self.SERIES:
            curve = self.curves[key]
            if self.chks[key].isChecked():
                y = np.fromiter(self.data[key], float)[keep]
                curve.setData(x, y, connect="finite")
                curve.show()
                last = self.data[key][-1]
                if np.isfinite(last):
                    parts.append("%s %.3f" % (name, last))
            else:
                curve.hide()
        self.plot.setXRange(-window, 0, padding=0.01)
        self.label.setText("RMS (µm): " + ", ".join(parts) if parts else "RMS (µm)")


class MplCanvas(FigureCanvasQTAgg):

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        super(MplCanvas, self).__init__(fig)

class ConditionDialog(QDialog):
    def __init__(self,parent):
        super().__init__(parent)

        self.setWindowTitle("SVD Condition #")

        self.sc = MplCanvas(self, width=5, height=4, dpi=100)
        #self.sc.axes.plot([0,1,2,3,4], [10,1,20,3,40])
        #self.setCentralWidget(sc)

        # Create a layout for the dialog
        layout = QVBoxLayout()
        layout.addWidget(self.sc)

        # Set the layout for the dialog
        self.setLayout(layout)

class IntensityDialogX(QDialog):
    def __init__(self,parent):
        super().__init__(parent)

        self.setWindowTitle("IntensityX")

        self.sc = MplCanvas(self, width=8, height=1, dpi=100)

        # Create a layout for the dialog
        layout = QVBoxLayout()
        layout.addWidget(self.sc)

        # Set the layout for the dialog
        self.setLayout(layout)
