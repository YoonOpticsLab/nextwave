Config folder for one computer
==============================

run_nextwave.bat uses config\<computer name>\ (the COMPUTERNAME environment variable).
To set up a new machine: copy this folder to config\%COMPUTERNAME% and edit it.
Another folder can be given instead: run_nextwave.bat <folder>

What goes in the folder (file names inside config.json and the XML are relative to it):

  config.json        Which plugins the engine loads, plus UI params (pupil centre, xml_file).
                     Without a camera, use plugin_rawplayer instead of plugin_flir:
                       "plugin_rawplayer": {"filename": "spots.bin"}
                     (filename is relative to the nextwave folder). Leave out plugin_alpao
                     if there is no mirror.
  <system>.xml       MiniWave-style system description: pupil size, lenslets, camera, mirror.
                     The mirror serial is the part after "|" in MirrorDriver of the
                     <MIRROR> with MirrorProvided="True", e.g. ALPAODM_DLL.dll|BAX581.
  InfluenceMatrix... The matrix named by MirrorInfluenceMatrix in the XML. It must have been
                     measured at the XML's pupil size (NextWave refuses AO if not).
  AlpaoActuatorPattern.txt   MirrorPatternArrayFile in the XML.
  BAXnnn, BAXnnn.acfg        Alpao's two files for the mirror (from Alpao, per serial).
                     Older mirrors on Alpao's DEV5 PCI card (PCI-DASK, e.g. BAL112): use
                       "plugin_alpao_pci": {}
                     instead of plugin_alpao. It runs alpao_pci_server.exe (32-bit, built next to
                     engine.exe with Alpao's acecs.dll/acedev5.dll) and talks to it through
                     shared memory. The mirror files (BAL112, BAL112.acfg) go here as above.
  omits.txt          Optional: box numbers to leave out.
  ui_state.json      Written by the UI (remembered slider values). Not committed.

Commit this computer's folder; other machines' folders are never touched by a pull of yours.
