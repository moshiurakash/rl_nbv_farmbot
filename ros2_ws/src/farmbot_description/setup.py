from setuptools import setup
from glob import glob
import os
package_name = 'farmbot_description'
setup(name=package_name, version='0.0.1', packages=[package_name],
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]),
                  ('share/' + package_name, ['package.xml']),
                  (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
                  (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='FarmBot learner', maintainer_email='example@example.com',
      description='Three-axis FarmBot gantry model', license='Apache-2.0')
