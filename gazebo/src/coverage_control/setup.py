from setuptools import setup
pkg = 'coverage_control'
setup(name=pkg, version='0.1.0', packages=[pkg],
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + pkg]),
                  ('share/' + pkg, ['package.xml']),
                  ('share/' + pkg + '/launch', ['launch/coverage.launch.py']),
                  ('share/' + pkg + '/worlds', ['worlds/arena.sdf'])],
      install_requires=['setuptools'], zip_safe=True,
      entry_points={'console_scripts': ['coverage_node = coverage_control.coverage_node:main',
                                          'dashboard = coverage_control.dashboard:main']})
