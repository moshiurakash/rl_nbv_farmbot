from setuptools import setup
from glob import glob
import os
package_name = 'farmbot_nbv'
setup(name=package_name, version='0.1.0', packages=[package_name],
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]),
                  ('share/' + package_name, ['package.xml']),
                  (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
                  (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
                  (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
                  (os.path.join('share', package_name, 'rollouts'), glob('rollouts/*.npz'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='Md Moshiur Rahman', maintainer_email='example@example.com',
      description='RL next-best-view demo on the FarmBot', license='Apache-2.0',
      entry_points={'console_scripts': ['rollout_player = farmbot_nbv.rollout_player:main']})
