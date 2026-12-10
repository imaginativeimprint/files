"""Run FIRST (root): proves flow installation works. Expect 0% packet loss."""
import mesh
net = mesh.make_net(); fab = mesh.Fabric(net)
print('directed links:', len(fab.links), '| host ports:', fab.hport)
path = ['s1', 's2', 's3', 's6', 's9']
fab.install(path, 1, 9, 60)
print(net.get('h1').cmd('ping -c 3 10.0.0.9'))
net.stop()
