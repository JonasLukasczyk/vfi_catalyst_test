from paraview.simple import Sphere

source = Sphere()
source.UpdatePipeline()

info = source.GetDataInformation()
print("type:", info.GetDataSetTypeAsString())
print("points:", info.GetNumberOfPoints())
print("bounds:", info.GetBounds())

import catalyst
import catalyst_conduit as conduit

node = conduit.Node()
node["test/value"] = 42

print(node)
print("Catalyst imports OK")
