from PyQt5.QtWidgets import (QWidget, QLabel, QScrollArea, QVBoxLayout, QHBoxLayout,
                             QGridLayout, QGroupBox, QTabWidget, QPushButton, QCheckBox,
                             QLineEdit, QDoubleSpinBox, QSpinBox, QSlider, QTextEdit, QShortcut, QApplication)
from PyQt5.QtGui import QPixmap, QImage, QFont, QKeySequence
from PyQt5.QtCore import Qt, QByteArray
from PyQt5.QtWidgets import QDockWidget
import PyQt5.QtGui as QtGui

from PyQt5.QtCore import QTimer

import numpy as np

from pyqtgraph.parametertree import ParameterTree

from nextwave_widgets import ActuatorPlot, MyBarWidget, WavefrontMap, ConditionPlot, RMSHistory

# Spot image display toggles: (attribute, checkbox text, keyboard key, tooltip)
DISPLAY_TOGGLES = [
    ("draw_boxes",     "Boxes",      "B", "Search boxes (red X: box with no valid spot)"),
    ("draw_centroids", "Centroids",  "C", "Measured spot centres"),
    ("draw_arrows",    "Arrows",     "A", "Arrows from reference to centroid (length set in Settings)"),
    ("draw_refs",      "References", "R", "Reference positions"),
    ("draw_crosshair", "Center",  "X", "Pupil center"),
    ("draw_pupil",     "Pupil",      "P", "Pupil edge"),
    ("draw_predicted", "Predicted",  "E", "Offline: predicted spot positions"),
    ("show_profiles",  "Line profiles", "", "Intensity along the row and column under the cursor"),
]

DOCK_STATE_VERSION = 1 # Bump if the docks change, so an old saved layout is ignored

QIMAGE_HEIGHT = 1024
QIMAGE_WIDTH = 1024

MAIN_HEIGHT_WIN = 1024
MAIN_WIDTH_WIN = 1800

CAM_EXPO_MIN = 40. / 1000.0
CAM_EXPO_MAX = (100 * 1000) / 1000.00
CAM_EXPO_STEPS = 1000 # Slider steps across log range
CAM_GAIN_MIN = 0
CAM_GAIN_MAX = 9.83


def createUI(self):
    self.key_control = False

    self.setWindowIcon(QtGui.QIcon("./resources/wave_icon.png"))
    self.setWindowTitle('NextWave')
    #self.setWindowTitle("Icon")

    self.widget_centrals = QWidget()
    self.scroll_central = QScrollArea()
    layout=QVBoxLayout()
    pixmap_label = QLabel()
    #pixmap_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    #pixmap_label.resize(SPOTS_WIDTH_WIN,SPOTS_HEIGHT_WIN)
    pixmap_label.setAlignment(Qt.AlignCenter)
    self.pixmap_label=pixmap_label

    im_np = np.ones((QIMAGE_HEIGHT,QIMAGE_WIDTH),dtype='uint8')
    #im_np = np.transpose(im_np, (1,0,2))
    qimage = QImage(im_np, im_np.shape[1], im_np.shape[0],
                    QImage.Format_Mono)
    pixmap = QPixmap(qimage)
    #pixmap = pixmap.scaled(SPOTS_WIDTH_WIN,SPOTS_HEIGHT_WIN, Qt.KeepAspectRatio)
    pixmap_label.setPixmap(pixmap)
    pixmap_label.mousePressEvent = self.button_clicked
    # Line profiles under the cursor ("Line profiles" checkbox)
    pixmap_label.setMouseTracking(True)
    pixmap_label.mouseMoveEvent = self.spot_mouse_moved
    pixmap_label.leaveEvent = self.spot_mouse_left

    #Scroll Area Properties
    self.scroll_central.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
    self.scroll_central.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
    self.scroll_central.setWidgetResizable(True)
    self.scroll_central.setWidget(self.pixmap_label)

    # Display bar above the spot image: what to draw on it (keyboard keys in brackets)
    row_display = QHBoxLayout()
    row_display.setContentsMargins(0, 0, 0, 0)
    self.display_checks = {}
    for attr, title, key, tip in DISPLAY_TOGGLES:
        chk = QCheckBox("%s (%s)" % (title, key) if key else title)
        chk.setToolTip(tip)
        chk.setChecked(bool(getattr(self, attr)))
        chk.toggled.connect(lambda checked, a=attr: self.set_display(a, checked))
        row_display.addWidget(chk)
        self.display_checks[attr] = chk
    row_display.addStretch(1)
    layout.addLayout(row_display)
    layout.addWidget(self.scroll_central,15)

    self.bar_plot = MyBarWidget()
    self.bar_plot.app = self
    row_bars = QHBoxLayout()
    row_bars.setSpacing(2)
    row_bars.addWidget(self.bar_plot.make_lock_widget()) # Y lock and slider, on the left
    row_bars.addWidget(self.bar_plot, 1)
    layout.addLayout(row_bars,5)
    self.widget_centrals.setLayout(layout)

    # Display panels: each goes in its own dock (see the end of createUI)
    self.actuator_plot = ActuatorPlot(self)
    self.actuator_plot.resize(200,200)
    self.wavefront_map = WavefrontMap(self)
    if not hasattr(self, "condition_plot"):
        self.condition_plot = ConditionPlot()
    self.rms_history = RMSHistory()

    self.widget_controls = QWidget()
    layout=QVBoxLayout()
    tabs = QTabWidget()
    tabs.setTabPosition(QTabWidget.North)
    tabs.setMovable(True)
    self.tabs = tabs

    l1 = QHBoxLayout()

    self.widget_op = QWidget()
    layout_op = QVBoxLayout()
    self.ops_pupil = QGroupBox('Pupil')
    self.ops_pupil.setStyleSheet(":title {font-weight: bold}") # Doesn't work
    layout_op.addWidget(self.ops_pupil)
    self.ops_source = QGroupBox('Camera/Source')
    layout_op.addWidget(self.ops_source)
    self.ops_dm = QGroupBox('DM')
    layout_op.addWidget(self.ops_dm)
    self.widget_op.setLayout(layout_op)

    panel_names = ["Operation", "Settings", "Config", "Offline"]
    pages = [QWidget(tabs) for nam in panel_names]
    for n, tabnames in enumerate(panel_names):
        tabs.addTab(pages[n], tabnames)

    pages[0].setLayout(layout_op)
    ### Pupil ops
    layout1 = QGridLayout(self.ops_pupil)
    y_curr = 0

    ### Arrows pad + center labels (row 0)
    self.m = 1
    btnU = QPushButton("\u2191") # u
    btnU.clicked.connect(lambda: self.move_center(0,-1) )
    layout1.addWidget(btnU, y_curr,5)
    self.chkMoveTipTilt = QCheckBox("TT")
    layout1.addWidget(self.chkMoveTipTilt, y_curr,6, alignment=Qt.AlignCenter)
    lbl = QLabel("Center X:")
    layout1.addWidget(lbl, y_curr,0)
    self.line_centerx = QLineEdit()
    self.line_centerx.setMaxLength(6)
    layout1.addWidget(self.line_centerx, y_curr,1)
    self.chkRecord = QCheckBox("Rec")
    self.chkRecord.clicked.connect(self.toggle_record)
    layout1.addWidget(self.chkRecord, y_curr,4, alignment=Qt.AlignCenter)
    y_curr += 1

    ### Arrows pad + center labels (row 1)
    btnL = QPushButton("\u2190") # l
    btnL.clicked.connect(lambda: self.move_center(-1,0) )
    layout1.addWidget(btnL, y_curr,4)
    self.chkMove = QCheckBox("")
    self.chkMove.clicked.connect(lambda: self.set_m(self.chkMove.isChecked()) )
    layout1.addWidget(self.chkMove, y_curr,5, alignment=Qt.AlignCenter)
    btnR = QPushButton("\u2192") # r
    btnR.clicked.connect(lambda: self.move_center(1,0) )
    layout1.addWidget(btnR, y_curr,6)
    lbl = QLabel("Center Y:")
    layout1.addWidget(lbl, y_curr,0)
    self.line_centery = QLineEdit()
    self.line_centery.setMaxLength(6)
    layout1.addWidget(self.line_centery, y_curr,1)
    y_curr += 1

    ### Arrows pad + center labels (row 2)
    btnD = QPushButton("\u2193") # d
    btnD.clicked.connect(lambda: self.move_center(0,1) )
    layout1.addWidget(btnD, y_curr,5)
    lbl = QLabel("Pupil at eye (mm):")
    lbl.setToolTip("Pupil diameter at the eye: pupil_diam in config.json, else OPTICS_PupilDiameter in the XML. The boxes cover it times OPTICS_PupilMagnificationFactor on the lenslets.")
    layout1.addWidget(lbl, y_curr,0)
    self.line_pupil_diam = QLineEdit()
    self.line_pupil_diam.setMaxLength(6)
    self.line_pupil_diam.textChanged.connect(self.pupil_changed)
    layout1.addWidget(self.line_pupil_diam, y_curr,1)
    y_curr += 1

    ### Iterative run controls
    self.it_start = QLineEdit("3.5")
    layout1.addWidget(self.it_start, y_curr,0)
    self.it_step = QLineEdit("0.25")
    layout1.addWidget(self.it_step, y_curr,1)
    self.it_stop = QLineEdit("6.4")
    layout1.addWidget(self.it_stop, y_curr,2)
    btn = QPushButton("Start")
    btn.clicked.connect(lambda: self.engine.offline.offline_startbox() )
    layout1.addWidget(btn, y_curr,3)
    btn = QPushButton("Run")
    btn.clicked.connect(lambda: self.iterative_run() )
    layout1.addWidget(btn, y_curr,4)
    btn = QPushButton("Step")
    btn.clicked.connect(lambda: self.iterative_step() )
    layout1.addWidget(btn, y_curr,5)
    btn = QPushButton("Reset")
    btn.clicked.connect(lambda: self.iterative_reset() )
    layout1.addWidget(btn, y_curr,6)
    y_curr += 1

    ### Frame navigation
    self.lbl_frame_curr = QLabel()
    layout1.addWidget(self.lbl_frame_curr, y_curr,0)
    btn = QPushButton("\u2190") # left
    btn.clicked.connect(lambda: self.offline_move(-1,True) )
    layout1.addWidget(btn, y_curr,1)
    btn = QPushButton("\u2192") # right
    btn.clicked.connect(lambda: self.offline_move(1,True) )
    layout1.addWidget(btn, y_curr,2)
    btn = QPushButton("Dialog")
    btn.clicked.connect(lambda: self.engine.offline.show_dialog() )
    layout1.addWidget(btn, y_curr,4)
    btn = QPushButton("Autoall")
    btn.clicked.connect(lambda: self.engine.offline.offline_autoall() )
    layout1.addWidget(btn, y_curr,5)
    btn = QPushButton("Save")
    btn.clicked.connect(lambda: self.engine.offline.offline_serialize() )
    layout1.addWidget(btn, y_curr,6)
    y_curr += 1

    ### Camera Ops
    layout1 = QGridLayout(self.ops_source)
    y_curr = 0

    ### Background controls
    self.chkBackSubtract = QCheckBox("Subtract background")
    self.chkBackSubtract.stateChanged.connect(self.sub_background)
    layout1.addWidget(self.chkBackSubtract, y_curr,0)
    btnBackSet = QPushButton("Set background")
    btnBackSet.clicked.connect(self.set_background)
    layout1.addWidget(btnBackSet, y_curr,1)
    self.chkReplaceSubtract = QCheckBox("Replace subtracted")
    self.chkReplaceSubtract.stateChanged.connect(self.replace_background)
    layout1.addWidget(self.chkReplaceSubtract, y_curr,2)
    btn1 = QPushButton("Background AUTO")
    btn1.clicked.connect(self.set_background_auto)
    layout1.addWidget(btn1, y_curr,3)
    y_curr += 1

    ### Threshold controls
    self.chkApplyThreshold = QCheckBox("Apply Thresholding")
    self.chkApplyThreshold.stateChanged.connect(self.click_apply_threshold)
    layout1.addWidget(self.chkApplyThreshold, y_curr,0)
    self.slider_threshold = QSlider(orientation=Qt.Horizontal)
    self.slider_threshold.setMinimum(0) # TODO: Get from camera
    self.slider_threshold.setMaximum(100) # TODO: Get from camera
    self.slider_threshold.valueChanged.connect(self.slider_threshold_changed)
    layout1.addWidget(self.slider_threshold, y_curr,1)
    self.threshold_val = QDoubleSpinBox()
    self.threshold_val.setDecimals(2)
    layout1.addWidget(self.threshold_val, y_curr,2)
    y_curr += 1

    ### Exposure controls
    lbl = QLabel("Exposure time (ms)")
    layout1.addWidget(lbl, y_curr,0)
    self.slider_exposure = QSlider(orientation=Qt.Horizontal)
    self.slider_exposure.setMinimum(0) # TODO: Get from camera
    self.slider_exposure.setMaximum(CAM_EXPO_STEPS)
    self.slider_exposure.valueChanged.connect(self.slider_exposure_changed)
    layout1.addWidget(self.slider_exposure, y_curr,1)
    self.exposure = QDoubleSpinBox()
    self.exposure.setDecimals(4)
    self.exposure.setMinimum(CAM_EXPO_MIN)
    self.exposure.setMaximum(CAM_EXPO_MAX)
    self.exposure.setKeyboardTracking(False) # Apply on Enter/focus-out, not every keystroke
    self.exposure.valueChanged.connect(self.spin_exposure_changed)
    layout1.addWidget(self.exposure, y_curr,2)
    y_curr += 1

    ### Gain controls
    lbl = QLabel("Gain (dB)")
    layout1.addWidget(lbl, y_curr,0)
    self.slider_gain = QSlider(orientation=Qt.Horizontal)
    self.slider_gain.setMinimum(0) # TODO: Get from camera
    self.slider_gain.setMaximum(95) # TODO: Get from camera
    self.slider_gain.valueChanged.connect(self.slider_gain_changed)
    layout1.addWidget(self.slider_gain, y_curr,1)
    self.gain = QDoubleSpinBox()
    self.gain.setMinimum(CAM_GAIN_MIN)
    self.gain.setMaximum(CAM_GAIN_MAX)
    layout1.addWidget(self.gain, y_curr,2)
    y_curr += 1

    ### DM Ops
    layout1 = QGridLayout(self.ops_dm)
    y_curr = 0

    ### Loop / flat controls
    layout1.addWidget(self.chkLoop, y_curr,0) # It's created above.. Need for order
    self.chkLoop.stateChanged.connect(self.loop_changed)
    btn = QPushButton("Do flat")
    btn.clicked.connect(self.flat_do)
    layout1.addWidget(btn, y_curr,1)
    btn = QPushButton("Do zero")
    btn.clicked.connect(self.zero_do)
    layout1.addWidget(btn, y_curr,2)
    btn = QPushButton("Save flat")
    btn.clicked.connect(self.flat_save)
    layout1.addWidget(btn, y_curr,3)
    y_curr += 1

    ### Search box / follow controls
    btn = QPushButton("Search box shift")
    btn.clicked.connect(lambda: self.show_zernike_dialog("Shift search boxes", self.engine.shift_search_boxes ) )
    layout1.addWidget(btn, y_curr,0)
    btn = QPushButton("Search box RESET")
    btn.clicked.connect(self.engine.reset_search_boxes)
    layout1.addWidget(btn, y_curr,1)
    btn = QPushButton("Load mirror file")
    btn.clicked.connect(self.load_mirror_file)
    layout1.addWidget(btn, y_curr,2)
    self.chkFollow = QCheckBox("Boxes follow centroids")
    self.chkFollow.stateChanged.connect(lambda: self.set_follow(self.chkFollow.isChecked()))
    layout1.addWidget(self.chkFollow, y_curr,3)
    y_curr += 1

    ### Reference controls
    btn = QPushButton("Reference shift")
    btn.clicked.connect(lambda: self.show_zernike_dialog("Shift references", self.engine.shift_references ) )
    layout1.addWidget(btn, y_curr,0)
    btn = QPushButton("Reference RESET")
    btn.clicked.connect(self.engine.reset_references)
    layout1.addWidget(btn, y_curr,1)
    btn = QPushButton("-")
    btn.clicked.connect(self.engine.defocus_minus)
    layout1.addWidget(btn, y_curr,2)
    btn = QPushButton("+")
    btn.clicked.connect(self.engine.defocus_plus)
    layout1.addWidget(btn, y_curr,3)
    y_curr += 1

    ### AO Delay / Defocus sliders
    self.label_aorate = QLabel("AO Delay: ")
    layout1.addWidget(self.label_aorate, y_curr,0)
    self.slider_aorate = QSlider(orientation=Qt.Horizontal)
    self.slider_aorate.setMinimum(1)
    self.slider_aorate.setMaximum(100)
    self.slider_aorate.valueChanged.connect(self.slider_aorate_changed)
    layout1.addWidget(self.slider_aorate, y_curr,1)
    self.slider_defocus = QSlider(orientation=Qt.Horizontal)
    self.slider_defocus.setMinimum(0)
    self.slider_defocus.setMaximum(2000)
    self.slider_defocus.setValue(1000)
    self.slider_defocus.valueChanged.connect(self.slider_defocus_changed)
    layout1.addWidget(self.slider_defocus, y_curr,2)
    self.label_defocus = QLabel("Defocus: ")
    layout1.addWidget(self.label_defocus, y_curr,3)
    y_curr += 1

    ### AO Bleed / Gain sliders
    self.label_aobleed = QLabel("AO Bleed: ")
    layout1.addWidget(self.label_aobleed, y_curr,0)
    self.slider_aobleed = QSlider(orientation=Qt.Horizontal)
    self.slider_aobleed.setMinimum(0)
    self.slider_aobleed.setMaximum(50) # x0.001: bleed 0..0.050
    self.slider_aobleed.setValue(0)
    self.slider_aobleed.valueChanged.connect(self.slider_aobleed_changed)
    layout1.addWidget(self.slider_aobleed, y_curr,1)
    self.slider_aogain = QSlider(orientation=Qt.Horizontal)
    self.slider_aogain.setMinimum(0)
    self.slider_aogain.setMaximum(100)
    self.slider_aogain.valueChanged.connect(self.slider_aogain_changed)
    layout1.addWidget(self.slider_aogain, y_curr,2)
    self.label_aogain = QLabel("AO Gain: ")
    layout1.addWidget(self.label_aogain, y_curr,3)
    y_curr += 1

    ### Modes / DM Fill
    self.modes = QDoubleSpinBox()
    self.modes.setMinimum(1)
    self.modes.setMaximum(97)
    self.modes.setValue(97)
    self.modes.valueChanged.connect(self.engine.modes_set)
    layout1.addWidget(self.modes, y_curr,0)
    self.label_valid_acts = QLabel("Valid Acts:")
    layout1.addWidget(self.label_valid_acts, y_curr,1)
    self.slider_dmfill = QSlider(orientation=Qt.Horizontal)
    self.slider_dmfill.setMinimum(0)
    self.slider_dmfill.setMaximum(1000)
    self.slider_dmfill.valueChanged.connect(self.slider_dmfill_changed)
    layout1.addWidget(self.slider_dmfill, y_curr,2)
    self.label_dmfill = QLabel("DM Fill: ")
    layout1.addWidget(self.label_dmfill, y_curr,3)
    y_curr += 1

    ### Condition / rebuild / apply Zernikes
    self.label_condition = QLabel("Cond #:")
    layout1.addWidget(self.label_condition, y_curr,0)
    btn1 = QPushButton("Rebuild")
    btn1.clicked.connect(self.engine.update_influence)
    layout1.addWidget(btn1, y_curr,1)
    self.zs_for_apply = QDoubleSpinBox()
    self.zs_for_apply.setMinimum(1)
    self.zs_for_apply.setMaximum(65)
    self.zs_for_apply.setValue(25)
    layout1.addWidget(self.zs_for_apply, y_curr,2)
    btn1 = QPushButton("Apply Zs.")
    btn1.clicked.connect(lambda: self.show_zernike_dialog("Apply Zs", self.engine.apply_zernikes ) )
    layout1.addWidget(btn1, y_curr,3)
    y_curr += 1

    ### Zonal modes / modal correction
    self.zonal_modes = QDoubleSpinBox()
    self.zonal_modes.setMinimum(1)
    self.zonal_modes.setMaximum(97)
    self.zonal_modes.setValue(85)
    layout1.addWidget(self.zonal_modes, y_curr,2)
    self.chkZonal = QCheckBox("Modal Correction")
    layout1.addWidget(self.chkZonal, y_curr,3)
    y_curr += 1

    ### Metric threshold / tiptilt / metric activation
    self.label_metric = QLabel("Metric Threshold: ")
    layout1.addWidget(self.label_metric, y_curr,0)
    self.slider_metric = QSlider(orientation=Qt.Horizontal)
    self.slider_metric.setMinimum(1)
    self.slider_metric.setMaximum(1000)
    self.slider_metric.setValue(200)
    self.slider_metric.valueChanged.connect(self.slider_metric_changed)
    layout1.addWidget(self.slider_metric, y_curr,1)
    self.chkActivateMetric = QCheckBox("Activate Metric")
    self.chkActivateMetric.stateChanged.connect(self.activate_metric)
    layout1.addWidget(self.chkActivateMetric, y_curr,2)
    self.chkRemoveTipTilt = QCheckBox("Remove tiptilt")
    self.chkRemoveTipTilt.setChecked(True)
    self.chkRemoveTipTilt.stateChanged.connect(self.do_remove_tiptilt)
    layout1.addWidget(self.chkRemoveTipTilt, y_curr,3)
    y_curr += 1

    ### Centroid extent / modal edges
    self.label_extent = QLabel("Centroid extent (px):")
    self.label_extent.setToolTip("Centroid uses (2*extent+1) x (2*extent+1) pixels around the brightest pixel in each box")
    layout1.addWidget(self.label_extent, y_curr,0)
    self.spin_extent = QSpinBox()
    self.spin_extent.setMinimum(0)
    self.spin_extent.setMaximum(50)
    self.spin_extent.setValue(5)
    self.spin_extent.valueChanged.connect(self.spin_extent_changed)
    layout1.addWidget(self.spin_extent, y_curr,1)
    self.chkBoxBackground = QCheckBox("Box background")
    self.chkBoxBackground.setToolTip("Subtract each box's background (its median pixel) before the centroid. "
                                     "Without it a bright background pulls centroids onto whole pixels.")
    self.chkBoxBackground.setChecked(True)
    self.chkBoxBackground.stateChanged.connect(self.do_box_background)
    layout1.addWidget(self.chkBoxBackground, y_curr,2)
    self.chkModalEdges = QCheckBox("Modal edges")
    self.chkModalEdges.setChecked(False)
    self.chkModalEdges.stateChanged.connect(self.do_modal_edges)
    layout1.addWidget(self.chkModalEdges, y_curr,3)
    y_curr += 1

    ### Closed loop holds the mirror while too few boxes are valid
    self.label_min_valid = QLabel("Min valid boxes (AO):")
    self.label_min_valid.setToolTip("Closed loop holds the mirror (no updates) while fewer than this share of "
                                    "boxes pass the metric/brightness checks, e.g. during a blink. 0 = off")
    layout1.addWidget(self.label_min_valid, y_curr,0)
    self.spin_min_valid = QSpinBox()
    self.spin_min_valid.setRange(0, 100)
    self.spin_min_valid.setSuffix(" %")
    self.spin_min_valid.setValue(50)
    self.spin_min_valid.setToolTip(self.label_min_valid.toolTip())
    self.spin_min_valid.valueChanged.connect(self.spin_min_valid_changed)
    layout1.addWidget(self.spin_min_valid, y_curr,1)
    self.label_edge_rings = QLabel("Leave out edge rings:")
    self.label_edge_rings.setToolTip("Outermost rings of boxes to ignore in the loop and the Zernikes/RMS. "
                                     "Their spots are partly lit, which gives false high-order spherical "
                                     "(Z24, Z40, Z60). Changing it re-Snaps.")
    layout1.addWidget(self.label_edge_rings, y_curr,2)
    self.spin_edge_rings = QSpinBox()
    self.spin_edge_rings.setRange(0, 3)
    self.spin_edge_rings.setValue(1)
    self.spin_edge_rings.setToolTip(self.label_edge_rings.toolTip())
    self.spin_edge_rings.valueChanged.connect(self.spin_edge_rings_changed)
    layout1.addWidget(self.spin_edge_rings, y_curr,3)
    y_curr += 1

    ### Zernike fit: only boxes with a spot, or fill the others from their neighbours
    self.chkFitValidOnly = QCheckBox("Fit Zernikes to valid boxes only")
    self.chkFitValidOnly.setToolTip("On: boxes with no valid spot get zero weight in the Zernike fit (and so "
                                    "in the RMS). Off: they are filled in from their neighbours, as before.")
    self.chkFitValidOnly.setChecked(True)
    self.chkFitValidOnly.stateChanged.connect(self.do_fit_valid_only)
    layout1.addWidget(self.chkFitValidOnly, y_curr,0,1,2)
    y_curr += 1

    ### Tikhanov correction
    self.chkAOPrecondition = QCheckBox("AO Tikhonov Precondition")
    self.chkAOPrecondition.setChecked(True)
    self.chkAOPrecondition.stateChanged.connect(self.do_ao_precondition)
    layout1.addWidget(self.chkAOPrecondition, y_curr,3)
    
    self.chkMidi = QCheckBox("MIDI")
    self.chkMidi.setChecked(True)
    self.chkMidi.stateChanged.connect(self.do_midi)
    layout1.addWidget(self.chkMidi, y_curr,2)

    self.chkKeyboard = QCheckBox("Keyboard commands")
    self.chkKeyboard.setChecked(True)
    self.chkKeyboard.stateChanged.connect(self.do_keyboard_enable)
    layout1.addWidget(self.chkKeyboard, y_curr,1)
    
    y_curr += 1
    
    btn1 = QPushButton("Set defocus pos0")
    layout1.addWidget(btn1, y_curr,1)
    btn1.clicked.connect(self.set_defocus_pos0) 
    
    btn1 = QPushButton("Set defocus pos1")
    layout1.addWidget(btn1, y_curr,2)
    btn1.clicked.connect(self.set_defocus_pos1) 
     
    y_curr = 0
    
    self.widget_mode_buttons = QWidget()
    layoutStatusButtons = QHBoxLayout(self.widget_mode_buttons)

    self.mode_btn1 = QPushButton("Init")
    layoutStatusButtons.addWidget(self.mode_btn1)
    self.mode_btn1.clicked.connect(self.mode_init)

    self.mode_btn2 = QPushButton("Snap")
    layoutStatusButtons.addWidget(self.mode_btn2)
    self.mode_btn2.clicked.connect(self.mode_snap)

    self.mode_btn3 = QPushButton("Run")
    layoutStatusButtons.addWidget(self.mode_btn3)
    self.mode_btn3.clicked.connect(self.mode_run)

    self.mode_btn_ao1 = QPushButton("Run1")
    layoutStatusButtons.addWidget(self.mode_btn_ao1)
    self.mode_btn_ao1.clicked.connect(self.engine.do_ao1)

    self.mode_btn4 = QPushButton("Stop")
    layoutStatusButtons.addWidget(self.mode_btn4)
    self.mode_btn4.clicked.connect(self.mode_stop)

    self.edit_num_runs = QLineEdit("999999")
    self.edit_num_runs.setMaxLength(6)
    layoutStatusButtons.addWidget(self.edit_num_runs)

    self.mode_btn2.setEnabled( True )
    self.mode_btn3.setEnabled( True )
    #self.mode_btn4.setEnabled( False )

    btn = QPushButton("Reset Counts")
    layoutStatusButtons.addWidget(btn)
    btn.clicked.connect(self.reset_counts)

    # Config
    layout1 = QGridLayout(pages[2])
    y_curr = 0
    lbl = QLabel("XML Config: ")
    layout1.addWidget(lbl, y_curr,0)
    self.edit_xml_filename = QLineEdit(self.json_data["params"]["xml_file"])
    layout1.addWidget(self.edit_xml_filename, y_curr,1)
    btn = QPushButton("Select")
    btn.clicked.connect(self.load_config)
    layout1.addWidget(btn, y_curr,2)
    #btn = QPushButton("Edit")
    #layout1.addWidget(btn, y_curr,3)
    #btn.clicked.connect(self.reload_config)
    y_curr += 1
    self.layout_config = layout1
    self.init_config_ui()

    # Settings
    layout1 = QGridLayout(pages[1])
    y_curr = 0
    self.param_tree = ParameterTree()
    self.param_tree.setParameters(self.p, showTop=False)
    layout1.addWidget(self.param_tree, y_curr,0)
    y_curr += 1
    btn = QPushButton("Apply")
    btn.clicked.connect(self.params_apply_clicked)
    layout1.addWidget(btn, y_curr,0)
    y_curr += 1

    #self.widget_status_buttons.setLayout(layoutStatusButtons)
    layout.addWidget(self.widget_mode_buttons,1)

    self.label_status0 = QLabel("Status: ")
    layout.addWidget(self.label_status0, 1)

    self.text_status = QTextEdit()
    self.text_status.setReadOnly(True)

    #layout.addWidget(self.text_status, 1)
    layout.addWidget(tabs, 20)

    #self.widget_controls = QGroupBox('Controls')
    self.widget_controls.setLayout(layout)

    font=QFont("Courier",18,QFont.Bold);
    #font.setStyleHint(QFont::TypeWriter);

    #layout.addWidget(QGroupBox('Statistics'), 20)
    self.text_stats = QTextEdit()
    self.text_stats.setCurrentFont(font)
    self.text_stats.setReadOnly(True)
    layout.addWidget(self.text_stats)

    # OFFLINE
    layout1 = QGridLayout(pages[3])
    y_curr = 0

    self.btn_off = QPushButton("Load Offline Source")
    self.btn_off.clicked.connect(self.offline_load_image)
    layout1.addWidget(self.btn_off, y_curr,0)
    y_curr += 1

    self.btn_off_back = QPushButton("Load Offline Background")
    self.btn_off_back.clicked.connect(self.offline_load_background)
    layout1.addWidget(self.btn_off_back, y_curr,0)
    y_curr += 1

    # Offline scroll image:
    self.scroll_off = QScrollArea()
    self.layout_off = QGridLayout()
    self.scroll_off.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
    self.scroll_off.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
    self.scroll_off.setWidgetResizable(True)
    self.widget_off = QWidget()
    self.scroll_off.setWidget(self.widget_off)
    self.widget_off.setLayout(self.layout_off)
    layout1.addWidget(self.scroll_off, y_curr,0)
    y_curr += 1

    self.chkOfflineAlgorithm = QCheckBox("Use offline algorithm")
    self.chkOfflineAlgorithm.stateChanged.connect(self.offline_algorithm)
    layout1.addWidget(self.chkOfflineAlgorithm, y_curr,0)
    y_curr += 1

    self.param_tree_offline = ParameterTree()
    self.param_tree_offline.setParameters(self.p_offline, showTop=False)

    # Main area: spots image + Zernike bars (fixed). Everything else is a dock that can be
    # moved, stacked as tabs, floated (double-click the title to put it back) or closed
    # (View menu brings it back). The arrangement is remembered in ui_state.json.
    self.setCentralWidget(self.widget_centrals)
    self.setDockNestingEnabled(True)

    def make_dock(title, name, widget):
        dock = QDockWidget(title, self)
        dock.setObjectName(name) # saveState/restoreState match docks by this
        dock.setWidget(widget)
        dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        return dock

    self.dock_dm = make_dock("DM", "dock_dm", self.actuator_plot)
    self.dock_wavefront = make_dock("Wavefront", "dock_wavefront", self.wavefront_map)
    self.dock_condition = make_dock("Condition #", "dock_condition", self.condition_plot)
    self.dock_controls = make_dock("Controls", "dock_controls", self.widget_controls)
    self.dock_rms = make_dock("RMS history", "dock_rms", self.rms_history)
    self.docks = [self.dock_dm, self.dock_wavefront, self.dock_condition, self.dock_rms, self.dock_controls]

    # Default: a display column (DM / wavefront / condition) then the controls, on the right
    self.addDockWidget(Qt.RightDockWidgetArea, self.dock_dm)
    self.splitDockWidget(self.dock_dm, self.dock_controls, Qt.Horizontal)
    self.splitDockWidget(self.dock_dm, self.dock_wavefront, Qt.Vertical)
    self.splitDockWidget(self.dock_wavefront, self.dock_condition, Qt.Vertical)
    self.tabifyDockWidget(self.dock_condition, self.dock_rms) # Tabs at the bottom of the display column
    self.dock_rms.raise_()
    self.resizeDocks([self.dock_dm, self.dock_controls], [450, 640], Qt.Horizontal)
    self.resizeDocks([self.dock_dm, self.dock_wavefront, self.dock_condition], [380, 380, 220], Qt.Vertical)
    self.default_dock_state = self.saveState(DOCK_STATE_VERSION)

    menu=self.menuBar().addMenu('&File')
    menu.addAction('&Export Centroids + Zernikes', self.export)
    menu.addAction('Export All &Zernikes', self.export_all)
    menu.addAction('Run &Calibration', self.do_calibration)
    menu.addAction('e&Xit', self.close)

    menu_view = self.menuBar().addMenu('&View')
    for dock in self.docks:
        menu_view.addAction(dock.toggleViewAction()) # Show/hide, with a check mark
    menu_view.addSeparator()
    menu_view.addAction('&Reset panel layout', self.reset_dock_layout)

    pixmap_label.setFocus()
    # Kept in a list so the "Keyboard commands" checkbox can enable/disable them
    self.shortcuts = []
    for keys, func in [("Ctrl+A", self.mode_snap),
                       ("Ctrl+S", self.mode_stop),
                       ("Ctrl+D", self.mode_run),
                       ("Ctrl+1", self.engine.defocus_minus10),
                       ("Ctrl+2", self.engine.defocus_minus01),
                       ("Ctrl+3", self.engine.defocus_plus01),
                       ("Ctrl+4", self.engine.defocus_plus10)]:
        shortcut = QShortcut(QKeySequence(keys), self)
        shortcut.activated.connect(func)
        self.shortcuts.append(shortcut)

    self.setWindowFlags(Qt.Window | Qt.WindowTitleHint | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
    # Fit the whole window, title bar included, inside the screen's work area (not under the taskbar).
    # setGeometry() places the inside of the window, which put the title bar above the screen.
    avail = QApplication.primaryScreen().availableGeometry()
    FRAME_W, FRAME_H = 16, 40 # Room for the border and title bar (exact sizes are only known once shown)
    self.resize(min(MAIN_WIDTH_WIN, avail.width()-FRAME_W), min(MAIN_HEIGHT_WIN, avail.height()-FRAME_H))
    self.move(avail.topLeft()) # move() places the frame, so the title bar is on screen

    saved = self.ui_state.get("dock_layout") if hasattr(self, "ui_state") else None
    if saved:
        self.restoreState(QByteArray.fromBase64(saved.encode()), DOCK_STATE_VERSION)
    self.show()
