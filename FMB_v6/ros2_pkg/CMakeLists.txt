cmake_minimum_required(VERSION 3.8)
project(fmb_blind_contact)
find_package(ament_cmake REQUIRED)
set(src "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(dst "share/${PROJECT_NAME}/runtime")
# Deliberate allowlist. No motor controller, simulator, hidden geometry or trial labels.
install(FILES
  ${src}/blind/__init__.py ${src}/blind/geometry.py ${src}/blind/packet.py
  ${src}/blind/kin.py ${src}/blind/tactile.py ${src}/blind/frontend.py ${src}/blind/feature.py
  ${src}/blind/contact.py ${src}/blind/unload.py DESTINATION ${dst}/blind)
install(FILES
  ${src}/ros2/__init__.py ${src}/ros2/tac3d.py ${src}/ros2/stamped.py ${src}/ros2/stream.py ${src}/ros2/withdrawal.py ${src}/ros2/measured_replay.py
  ${src}/ros2/gravity.py ${src}/ros2/entry.py ${src}/ros2/grip_height.py ${src}/ros2/background.py
  ${src}/ros2/pose_planning_node_realtime_contact_line_v2.py DESTINATION ${dst}/ros2)
install(FILES ${src}/profiles/__init__.py ${src}/profiles/contact_refit.py ${src}/profiles/qualification.py ${src}/profiles/gravity_fit.py DESTINATION ${dst}/profiles)
install(FILES ${src}/tools/__init__.py ${src}/tools/journal.py ${src}/tools/windows.py
  ${src}/tools/marker_tape.py ${src}/tools/optical_tape.py DESTINATION ${dst}/tools)
install(FILES ${src}/assets/catalogue.npz DESTINATION ${dst}/assets)
install(FILES ${src}/assets/iiwa14/model.json DESTINATION ${dst}/assets/iiwa14)
install(FILES ${src}/configs/tac3d.example.json ${src}/ros2/stamped.example.json DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/contact DESTINATION lib/${PROJECT_NAME})
ament_package()
