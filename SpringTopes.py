import numpy as np
import pygame as pg

## PYGAME SETUP
pg.init()
screen = pg.display.set_mode((1920, 1080))
clock = pg.time.Clock()
pg.display.set_caption("SpringTopes V1.3.1")
running = True 
dt = 0

## CONSTANTS
# F = edge spring force
F = 0.05
# FC = coplanar spring force
FC = 0.15
# RF = regularity force
RF = 0.05
# ZS = zoom speed
ZS = 1.03
# CD = cooldown (in seconds)
CD = 0.2
if F > 0.6: F = 0.6
# D is only used to set up the tetrahedron
D = 50
# L is the edge length
L = 120
# CAM is camera sensitivity
CAM = 0.25
FONT = pg.font.Font("freesansbold.ttf", 16)
framerate = 60

## GLOBAL VARIABLES
# set up base tetrahedron:
allPoints = [pg.Vector3(D,D,D), pg.Vector3(-D,D,-D), pg.Vector3(D,-D,-D), pg.Vector3(-D,-D,D)]
allFaces = [[0,1,2],[0,2,3],[0,3,1],[1,3,2]]
stress = [0,0,0,0]
colors = [(255,0,0), (0,255,0), (0,0,255), (127,126,0)]
move = [pg.Vector3(0,0,0)]
for i in range(len(allPoints)-1):
    move.append(pg.Vector3(0,0,0))
selectedTri = 0
selectedPoint = 0
GAS = 0
orders = [0]

# camera basis vectors & parameters
cam = pg.Vector3(1,0,0)
camY = pg.Vector3(0,1,0)
camZ = pg.Vector3(0,0,1)
zoom = 1
rot = 0
tilt = 0
twist = 0

# random things to tell the program what's going on
opCool = 0
newPoints = 0
saveColor = (0,0,0)
rf = True
stressMode = 1
gui = 0
processing = True

# set up the base tetrahedron, all faces should always be clockwise
def resetToTet():
    global allPoints
    global allFaces
    global colors
    global move
    global selectedTri
    global selectedPoint
    global GAS
    global orders
    global stress

    allPoints = [pg.Vector3(D,D,D), pg.Vector3(-D,D,-D), pg.Vector3(D,-D,-D), pg.Vector3(-D,-D,D)]
    allFaces = [[0,1,2],[0,2,3],[0,3,1],[1,3,2]]
    stress = [0,0,0,0]
    colors = [(255,0,0), (0,255,0), (0,0,255), (127,126,0)]
    move = [pg.Vector3(0,0,0)]
    for i in range(len(allPoints)-1):
        move.append(pg.Vector3(0,0,0))
    selectedTri = 0
    selectedPoint = 0
    GAS = 0
    orders = [0]

# transforms a point to its coordinates on the screen
def transform(point):
    pointR = pg.Vector3(0,point.y,0)
    pointR.x = np.arctan2(point.z,point.x)
    pointR.z = np.sqrt(np.square(point.x) + np.square(point.z))

    output = pg.Vector2(0,0)
    output.x = pointR.z * np.sin(rot + pointR.x)
    output.y = np.cos(rot + pointR.x)*np.sin(tilt) * pointR.z + pointR.y * np.cos(tilt)

    output *= zoom
    output = output.rotate_rad(twist)

    output.x += screen.get_width() / 2
    output.y += screen.get_height() / 2

    return output

# finds the normal vector of a set of points
def findNormal(P):
    # find the shape's normal vector through averaging cross products (optimize this later if you can figure it out)
    if isinstance(P[0], int):
        Xa = [allPoints[x] for x in P]
    else:
        Xa = P
    Xa = [i for i in Xa if i != 0]
    Xb = [Xa[-1]] + Xa[:-1]
    Xa = [Xa_i - Xb_i for Xa_i, Xb_i in zip(Xa, Xb)]
    Xb = [Xa[-1]] + Xa[:-1]
    Xa = [np.cross(Xa_i, Xb_i) for Xa_i, Xb_i in zip(Xa, Xb)]
    Xb = sum(Xa)
    if np.linalg.norm(Xb) == 0:
        return pg.Vector3(0,0,0.01)
    else:
        return -Xb / np.linalg.norm(Xb)

# prepares a new polygon
def createPoly(RGB,P):
    global orders
    normal = findNormal(P)
    difference = 1 - np.arccos(np.dot(normal,cam)) / np.pi * 2
    if np.isnan(difference):
        difference = 1

    # decide where onscreen (x,y) to render points
    shape = P
    shape = [i for i in shape if i != 0]
    shape = [transform(i) for i in shape]

    # render based on centroid and closest face
    avg = sum([np.linalg.norm(x - cam * 5000) for x in P]) / len(P)
    mini = min([np.linalg.norm(x - cam * 5000) for x in P])
    layer = mini * 2 + (avg-mini)
    if np.isnan(layer): layer = 0
    layer = int(layer*1000) # randomly 1000

    if difference < 0:
        #orderPoly(tuple([np.abs(difference)*x for x in RGB]), shape, avg)
        if orders == [0]:
            orders = [[layer, [tuple([np.abs(difference)*x for x in RGB])], shape]]
        else:
            orders.append([layer, [tuple([np.abs(difference)*x for x in RGB])], shape])

# gives True if M is within the triangle formed by a, b, and c
def isWithinTriangle(M,a,b,c):
    if (((b[0] - a[0])*(M[1] - a[1]) > (b[1] - a[1])*(M[0] - a[0])) & ((c[0] - b[0])*(M[1] - b[1]) > (c[1] - b[1])*(M[0] - b[0])) & ((a[0] - c[0])*(M[1] - c[1]) > (a[1] - c[1])*(M[0] - c[0]))):
        return True
    else:
        return False

# extension of triangle detection
def isWithinPoly(M,P):
    global allPoints
    n = 0
    result = False
    for i in range(len(P)-2):
        result = result or isWithinTriangle(M,transform(allPoints[P[0]]),transform(allPoints[P[i+1]]),transform(allPoints[P[i+2]]))
    return result

# adds new random colors to the list
def newColor(L = 1):
    for i in range(L):
        newColors = [np.random.randint(0,256)]
        newColors.insert(np.random.randint(0,2), 255 - newColors[0])
        newColors.insert(np.random.randint(0,3), 0)

        colors.append(tuple(newColors))
if len(colors) < len(allFaces):
    newColor(len(allFaces) - len(colors))

# orders faces by their depths
def sortFaceDepth(recolor = False):
    global orders
    global allFaces
    global colors
    # order every face by depth to prepare for tetrahedral augmentations
    orders = [0]
    for i in range(len(allFaces)):
        avg = sum([allPoints[p] for p in allFaces[i]], pg.Vector3(0,0,0)) / len(allFaces[i])
        layer = np.linalg.norm(avg - cam * 5000)
        if np.isnan(layer): layer = 0
        layer = int(layer*10000)

        # orders the faces to be rendered
        if orders == [0]:
            orders = [[layer, i]]
        else:
            orders.append([layer, i])
    
    # similar ordering algorithm is used later for rendering
    if recolor: depths = [y[0] for y in sorted(orders, key= lambda x: x[0])]
    orders = [y[1] for y in sorted(orders, key= lambda x: x[0])]
    newFaces = allFaces[:]
    newColors = colors[:]

    if recolor:
        mini = depths[0]
        maxi = depths[-1]
        seeds = [np.random.randint(0,2), np.random.randint(0,3)]

    for i in range(len(allFaces)):
        newFaces[i] = allFaces[orders[i]]

        if not recolor:
            newColors[i] = colors[orders[i]]
        else:
            newColor = [(int)(255 * (depths[i] - mini) / (maxi - mini))]
            newColor.insert(seeds[0], 255 - newColor[0])
            newColor.insert(seeds[1], 0)

            newColors[i] = tuple(newColor)
    
    allFaces = newFaces[:]
    colors = newColors[:]
    orders = [0]

# orders points by their depths
def sortPointDepth(reference):
    global orders
    global newPoints

    orders = [0]
    for i in range(len(allPoints)):
        layer = np.linalg.norm(allPoints[i] - reference * 5000)
        if np.isnan(layer): layer = 0
        layer = int(layer*10000)

        if orders == [0]:
            orders = [[layer, i]]
        else:
            orders.append([layer, i])
    
    depths = [y for y in sorted(orders, key= lambda x: x[0])]
    orders = [y[1] for y in depths]
    newPoints = allPoints[:]

    # the only purpose of newPoints being here is to ensure that the nearest point to the camera if multiple are clicked at once is the one calculated
    for i in range(len(allPoints)):
        newPoints[i] = allPoints[orders[i]]
    
    return depths

# makes rings and their points for totem pole loading
def buildPointsAndRings(symmetry, structure):
    newRings = []
    newPoints = []
    depth = 0
    n = 0

    # make the top spiked if asked
    if structure[0] == 0:
        newPoints.append(pg.Vector3(0,0.01,0))
        newRings.append([n])
        n += 1
        depth += L/3

    # add rotationally symmetric "totem pole" points
    for i in range(structure[1]):
        for l in range(symmetry):
            pt = pg.Vector3(L*0.5/np.sin(np.pi/symmetry),depth,0).rotate_rad(2*np.pi*l/symmetry, pg.Vector3(0,1,0))
            if i%2 == 1 and symmetry == 2:
                newPoints.append(pt.rotate_rad(np.pi/2, pg.Vector3(0,1,0)))
            else:
                newPoints.append(pt)
        newRings.append([n+i for i in range(symmetry)])
        n += symmetry
        depth += L/3

    # make the bottom spiked if asked
    if structure[2] == 0:
        newPoints.append(pg.Vector3(0,depth,0))
        newRings.append([n])
        n += 1

    return [newRings, newPoints]

# makes faces for totem pole loading
def buildFaces(symmetry, allRings, caps, instructions):
    newFaces = []
    if caps[0] == 1:
        if symmetry != 2:
            newFaces.append([i for i in allRings[0]])
    elif caps[0] == 2:
        bigFace = []
        for i in range(len(allRings[0])):
            bigFace.append(allRings[0][i])
            bigFace.append(allRings[1][i])
        newFaces.append(bigFace)

    # repeat faces for each rotationally-symmetric piece
    for i in range(symmetry):
        for x in instructions:
            face = []
            for b in x:
                face.append(rings[b[0]][(i+b[1])%(len(rings[b[0]]))])
            newFaces.append(face)

    if caps[2] == 1:
        if symmetry != 2:
            top = [i for i in allRings[-1]]
            top.reverse()
            newFaces.append(top)
    elif caps[2] == 2:
        bigFace = []
        last = allRings[-1]
        last.reverse()
        secLast = allRings[len(allRings)-2]
        secLast.reverse()

        for i in range(len(allRings[-1])):
            bigFace.append(secLast[i])
            bigFace.append(last[i])
        newFaces.append(bigFace)

    return newFaces

# makes a pastable totem pole from the current shape
def createTotemData(normal):
    global opCool
    global gui
    global allPoints
    global allFaces
    failed = False
    
    # newPoints is points for this reference frame
    depthData = sortPointDepth(normal)
    depths = [x[0] for x in depthData]
    shuffleKey = [x[1] for x in depthData]
    recent = 0
    rings = []

    # tells which points are in each "ring"
    for i in range(len(depths)):
        if np.abs(depths[i] - recent) < 2500: # completely arbitrary precision, should be about right though
            rings[-1].append(i)
        else:
            rings.append([])
            rings[-1].append(i)
        recent = depths[i]
    
    for i in range(len(rings)):
        for j in range(len(rings[i])):
            rings[i][j] = shuffleKey[rings[i][j]]
    
    # orients structure upright
    axis = np.cross(pg.Vector3(0,1,0),normal)
    angle = np.arccos(np.dot(pg.Vector3(0,1,0),normal))
    rotPoints = [pg.Vector3.rotate_rad(x,-angle,axis) for x in allPoints]

    # orders rings by their rotation order
    for i in range(len(rings)):
        if len(rings[i]) > 1:
            sorter = []
            for y in rings[i]:
                sorter.append([np.arctan2(rotPoints[y].x,rotPoints[y].z),y])
            sorter = [y for y in sorted(sorter, key= lambda t: t[0])]
            rings[i] = [b[1] for b in sorter]

    # a lot of monotonous logic finding what the caps, symmetries, and layers are
    lengths = [len(x) for x in rings]
    
    ringsNoCaps = rings[:]
    topCap = 1
    botCap = 1
    if len(rings[0]) == 1:
        topCap = 0
        lengths.pop(0)
        ringsNoCaps.pop(0)
    if len(rings[-1]) == 1:
        botCap = 0
        lengths.pop(-1)
        ringsNoCaps.pop(-1)
    
    symmetry = min(lengths)
    if symmetry == 1:
        failed = True
    lengths = [x/symmetry for x in lengths]

    # quick final test to see if the totem pole is valid (easiest to do here)
    if set(lengths) != set([int(x) for x in lengths]):
        failed = True
    
    if not failed:
        if lengths[0] == 2:
            topCap = 2
        if lengths[-1] == 2:
            botCap = 2
        
        # chops up each ring into equal sub-rings
        finalRings = []
        for i in range(len(lengths)):
            spl = int(lengths[i])
            if spl == 1:
                finalRings.append(ringsNoCaps[i])
            else:
                for l in range(spl):
                    finalRings.append(ringsNoCaps[i][l::spl])
        
        if topCap == 0:
            finalRings.insert(0,rings[0])
        if botCap == 0:
            finalRings.append(rings[-1])
        
        # find each point's ring coordinates
        shuffleKey = [0 for x in allPoints]
        for i in range(len(finalRings)):
            for j in range(len(finalRings[i])):
                if len(finalRings[i]) > 1:
                    shuffleKey[finalRings[i][j]] = [i,j]
                else:
                    shuffleKey[finalRings[i][j]] = [i,-1]
        
        # makes sure each face added is unique
        pairedFaces = []
        for x in allFaces:
            dupe = False
            new = [shuffleKey[y][:] for y in x]

            # for each set of identical faces, there is only one representation with at least one zero-valued index and no negatives
            
            # decreases faces to their lowest equivalent value
            for i in range(symmetry):
                stop = False
                for x in new:
                    if x[1] == 0:
                        stop = True
                        break
                if stop:
                    break
                for i in range(len(new)):
                    new[i][1] -= 1

            # takes out parts that go through multiple "loops"
            for i in range(symmetry):
                for j in range(len(new)):
                    if new[j][1] > symmetry / 2:
                        new[j][1] -= symmetry
                        negPart = new[j][1]
                        for k in range(len(new)):
                            new[k][1] -= negPart

            for i in range(len(new)):
                if new[i][1] < 0:
                    new[i][1] = 0
            
            # you heard it here folks, deep copying on the fly because python can't have the most basic utilities (and pygbag HATES extensions)
            check = []
            checkA = [x[0] for x in new]
            checkB = [x[1] for x in new]
            for i in range(len(checkA)):
                check.append([checkA[i],checkB[i]])

            if symmetry == 2:
                #tester = [x[0] for x in new]
                #if tester.count(0) == 2 or tester.count(len(finalRings) - 1) == 2:
                    for k in range(len(check)):
                        check[k][1] = check[k][1] - 1
                        if check[k][1] == -1:
                            check[k][1] = 1
                    
            for i in range(len(new)):
                if cycle(new,i) in pairedFaces:
                    dupe = True
                    break
                if symmetry == 2:
                    if cycle(check,i) in pairedFaces:
                        dupe = True
                        break

            ringsInvolved = [new[i][0] for i in range(len(new))]
            capTest = []

            for x in new:
                if x[0] == ringsInvolved[0]:
                    capTest.append(x[1])
            
            if (len(set(capTest)) == symmetry and symmetry != 2) or len(set(ringsInvolved)) == 1:
                dupe = True

            if not dupe:
                pairedFaces.append(new)
        
        # flip because i guessed the chirality wrong many moons ago
        pairedFaces = [x[::-1] for x in pairedFaces]
        if symmetry == 2:
            print("why me")
            #sometimes ends up inverted?

        result = str([symmetry, [topCap,int(sum(lengths)),botCap], pairedFaces])
        result = result.replace(" ", "")
        pg.scrap.put_text(result)
    gui = 0
    opCool = CD * framerate

# cycles a list by a certain number of times
def cycle(list, times):
    newList = list[:]
    newList += list[:times]
    newList = newList[times:]
    return newList


while running:
    wheel = 0
    ## RESET (#X to print, #J + #L to reset, #ESC to leave)
    for event in pg.event.get():
        if event.type == pg.QUIT:
            running = False
        elif event.type == pg.MOUSEWHEEL:
            wheel = event.y

        
    screen.fill("black")

    if pg.key.get_pressed()[pg.K_ESCAPE]:
        running = 0
    
    if pg.key.get_pressed()[pg.K_x] & (opCool <= 0):
        # copy components to clipboard
        truncPoints = [x[:] for x in allPoints[:]]
        for x in truncPoints:
            for i in range(len(x)):
                x[i] = int(x[i])
        save = "[" + str(truncPoints[:]) + ", " + str(allFaces[:]) + ", " + str(colors[:]) + ", " + str(int(GAS*100)) + ", " + str(rf) + "]"
        save = save.replace(" ", "")
        pg.scrap.put_text(save)
        opCool = CD * framerate

    if pg.key.get_pressed()[pg.K_j] & pg.key.get_pressed()[pg.K_l]:
        resetToTet()

    ## CAMERA (#I zoom in, #O zoom out, #CLICK pan camera)
    if pg.key.get_pressed()[pg.K_o]:
        zoom *= ZS
    if pg.key.get_pressed()[pg.K_i]:
        zoom *= 1 / ZS
    if wheel != 0:
        zoom *= np.pow(ZS*1.1,wheel)

    # rotate axis about x then y if mouse pressed
    displacement = pg.Vector2(pg.mouse.get_rel())
    displacement.y = displacement.y * -1
    if pg.mouse.get_pressed()[0]:
        # rotate about x & y parts for movement
        camZ = pg.Vector3.rotate(camZ, displacement.x*CAM, camY)
        cam = pg.Vector3.rotate(cam, displacement.x*CAM, camY)

        camY = pg.Vector3.rotate(camY, displacement.y*CAM, camZ)
        cam = pg.Vector3.rotate(cam, displacement.y*CAM, camZ)

        # convert camera to rot, tilt, twist
        Vcam = cam * 1.1
        VcamZ = camZ * 1.1
        VcamY = camY * 1.1

        rot = -np.arctan2(Vcam.z,Vcam.x)

        Vcam = pg.Vector3.rotate_rad(Vcam, -rot, (0,1,0))
        VcamZ = pg.Vector3.rotate_rad(VcamZ, -rot, (0,1,0))
        VcamY = pg.Vector3.rotate_rad(VcamY, -rot, (0,1,0))

        tilt = -np.arctan2(Vcam.y,Vcam.x)
     
        Vcam = pg.Vector3.rotate_rad(Vcam, tilt, (0,0,1))
        VcamZ = pg.Vector3.rotate_rad(VcamZ, tilt, (0,0,1))
        VcamY = pg.Vector3.rotate_rad(VcamY, tilt, (0,0,1))

        twist = -np.arctan2(VcamZ.y,VcamZ.z)

    # calculate camera vector (if ever needed):
    #cam = pg.Vector3(np.cos(rot) * np.cos(tilt), -np.sin(tilt), -np.sin(rot) * np.cos(tilt))

    #1/2/3/R setting stress modes and RF force OR generating totem poles:
    if gui != 3 and gui >= 0:
        if pg.key.get_pressed()[pg.K_1]:
            stressMode = 1
        elif pg.key.get_pressed()[pg.K_2]:
            stressMode = 2
        elif pg.key.get_pressed()[pg.K_3]:
            stressMode = 3
    
    if pg.key.get_pressed()[pg.K_r] & (opCool <= 0):
        if rf:
            rf = False
        else:
            rf = True
        opCool = CD * framerate
    
    # only ever called to generate a totem pole
    # point case:
    if pg.key.get_pressed()[pg.K_e] and gui == -1:
        sortPointDepth(cam)
        point = -1

        for i in range(len(newPoints)):
            if (np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - transform(newPoints[i])) < 15):
                point = orders[i]
                break
        
        if point != -1:
            localFaces = [x for x in allFaces if point in x]
            normal = pg.Vector3(0,0,0)

            for x in localFaces:
                normal += findNormal(x)
            
            createTotemData(-normal/pg.Vector3.length(normal))

    # edge case:
    if pg.key.get_just_pressed()[pg.K_e] and gui == -2:
        sortFaceDepth()

        if (selectedTri == 0):
            for x in allFaces:
                if isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                    selectedTri = x
                    saveColor = colors[allFaces.index(x)]
                    colors[allFaces.index(x)] = (255,255,255)
                    # don't do any more operations until the second face is selected
                    break
        else:
            failed = True
            normal = pg.Vector3(findNormal(selectedTri))
            for x in allFaces:
                if (len(list(set(x).intersection(selectedTri))) == 2) and isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                    failed = False
                    normal += pg.Vector3(findNormal(x))
                    break
            
            if not failed:
                createTotemData(-normal/pg.Vector3.length(normal))
            else:
                selectedTri = 0
                opCool = CD * framerate
            colors[allFaces.index(selectedTri)] = saveColor

    # face case
    if pg.key.get_pressed()[pg.K_e] and gui == -3:
        for x in allFaces:
            if isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                createTotemData(-findNormal(x))
                break

    #A pyramidial augmentations
    if pg.key.get_pressed()[pg.K_a] & (opCool <= 0):
        # make sure you are calculating the relevant (visible) faces
        sortFaceDepth()

        # execute augmentation
        for x in allFaces:
            if (selectedTri != x) & isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                normal = -findNormal(x)
                ## place point a bit off of the centroid
                centroid = [allPoints[x[i]] for i in range(len(x))]
                centroid = sum(centroid, pg.Vector3(0,0,0)) / len(x)
                if pg.key.get_pressed()[pg.K_LCTRL]:
                    newPos = centroid + normal * -0.8 * L
                else:
                    newPos = centroid + normal * 0.8 * L
                allPoints.append(pg.Vector3(newPos))
                move.append(pg.Vector3(0,0,0))

                # remove the old face and create a pyramid with the new:
                oldFace = x
                colors.pop(allFaces.index(x))
                allFaces.remove(x)

                for i in range(len(oldFace)):
                    allFaces.append([len(allPoints) - 1,oldFace[i-1],oldFace[i]])

                newColor(len(oldFace))

                # no more operations for a half second
                opCool = framerate * CD
                break

    #D pyramidial diminishing (the opposite of A)
    if pg.key.get_pressed()[pg.K_d] & (opCool <= 0):
        # make sure you get the closest point to the camera
        sortPointDepth(cam)

        for i in range(len(newPoints)):
            # check the local vertex group (orders[i] is the selected point)
            localFaces = [x for x in allFaces if orders[i] in x]
            vertexType = [len(x) for x in localFaces]

            if (np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - transform(newPoints[i])) < 15) & (set(vertexType) == {3}):
                # remove the three diminished faces:
                for x in localFaces:
                    colors.pop(allFaces.index(x))
                    allFaces.remove(x)
                
                # create a new face based on existing data:
                newFace = localFaces[:]
                for p in range(len(newFace)):
                    newFace[p] = newFace[p][newFace[p].index(orders[i]):] + newFace[p][:newFace[p].index(orders[i])]
                    newFace[p] = newFace[p][1:3]
                
                # order newFace's "dominoes" and extract the new face:
                sortFace = [newFace[0]]
                newFace.pop(0)

                # count is here to prevent it from making an infinite loop
                count = 0
                while (len(newFace) > 0) & (count < 20):
                    count += 1
                    for x in newFace:
                        if x[0] == sortFace[-1][1]:
                            sortFace.append(x)
                            newFace.remove(x)
                            break
                newFace = [sortFace[n][0] for n in range(len(sortFace))]

                allFaces.append(newFace)
                newColor()

                # remove the diminished point from main lists:
                for j in range(len(allFaces)):
                    for l in range(len(allFaces[j])):
                        if allFaces[j][l] >= orders[i]:
                            allFaces[j][l] -= 1
                
                move.pop(orders[i])
                allPoints.pop(orders[i])

                # no more operations for a half second
                opCool = framerate * CD
                break
        orders = [0]

    #K remove a face
    if pg.key.get_pressed()[pg.K_k] & (opCool <= 0):
        # make sure you are calculating the relevant (visible) faces
        sortFaceDepth()
    
        # execute removal
        for x in allFaces:
            if (selectedTri != x) & isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                # remove the old face and create a pyramid with the new:
                oldFace = x
                colors.pop(allFaces.index(x))
                allFaces.remove(x)

    
                # no more operations for a half second
                opCool = framerate * CD
                break

    #C recolor faces
    if pg.key.get_pressed()[pg.K_c] & (opCool <= 0):
        # make sure you are calculating the relevant (visible) faces
        sortFaceDepth(True)

        opCool = framerate * CD

    #M merge two points
    if pg.key.get_pressed()[pg.K_m] & (opCool <= 0):
        sortPointDepth(cam)
        if selectedPoint == 0:
            # find what point you are clicking
            for x in newPoints:
                if np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - transform(x)) < 15:
                    selectedPoint = x
                    opCool = CD * framerate
                    break
        else:
            failed = 1
            # find secondary point
            for x in newPoints:
                if np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - transform(x)) < 15:
                    # merge the two points' data
                    old = allPoints.index(selectedPoint)
                    new = allPoints.index(x)

                    if old == new: continue

                    # removes point from main list:
                    for j in range(len(allFaces)):
                        for l in range(len(allFaces[j])):
                            if allFaces[j][l] > old:
                                allFaces[j][l] -= 1
                            elif allFaces[j][l] == old:
                                if new > old:
                                    allFaces[j][l] = new - 1
                                else:
                                    allFaces[j][l] = new
                    
                    move.pop(old)
                    allPoints.pop(old)

                    selectedPoint = 0
                    opCool = CD * framerate

                    break

            if failed == 1:
                selectedPoint = 0
                opCool = CD * framerate
            
        orders = [0]

    #U invert all faces
    if pg.key.get_pressed()[pg.K_u] & (opCool <= 0):
        for x in allFaces:
            x = x.reverse()
        opCool = CD * framerate

    #E disphenoid swap
    if pg.key.get_pressed()[pg.K_e] & (opCool <= 0):
        sortFaceDepth()
        if (selectedTri == 0):
            for x in allFaces:
                if (len(x) == 3) & isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                    selectedTri = x
                    saveColor = colors[allFaces.index(x)]
                    colors[allFaces.index(x)] = (255,255,255)
                    # don't do any more operations until the second face is selected
                    opCool = CD * framerate
                    break
        else:
            failed = 1
            for x in allFaces:
                if ((len(list(set(x).intersection(selectedTri))) == 2) and (len(x) == 3)) and isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                    failed = 0
                    # lazy way of making the tris end with their shared components
                    firstTri = selectedTri[:]
                    secondTri = x
                    for i in range(2):
                        if (firstTri[0] == list(set(secondTri).intersection(firstTri))[0]) or (firstTri[0] == list(set(secondTri).intersection(firstTri))[1]):
                            firstTri.append(firstTri[0])
                            firstTri.pop(0)
                        if (secondTri[0] == list(set(secondTri).intersection(firstTri))[0]) or (secondTri[0] == list(set(secondTri).intersection(firstTri))[1]):
                            secondTri.append(secondTri[0])
                            secondTri.pop(0)
                    
                    # change some points to flip the triangles
                    firstTri[2] = secondTri[0]
                    secondTri[2] = firstTri[0]

                    allFaces[allFaces.index(x)] = firstTri
                    colors[allFaces.index(selectedTri)] = saveColor
                    allFaces[allFaces.index(selectedTri)] = secondTri

                    selectedTri = 0
                    opCool = CD * framerate
                    break
            if failed == 1:
                colors[allFaces.index(selectedTri)] = saveColor
                selectedTri = 0
                opCool = CD * framerate

    #F triangular fold (previous but instead removes the edge)
    if pg.key.get_pressed()[pg.K_f] & (opCool <= 0):
        if (selectedTri == 0):
            sortFaceDepth()
            for x in allFaces:
                if (len(x) == 3) & isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                    selectedTri = x
                    saveColor = colors[allFaces.index(x)]
                    colors[allFaces.index(x)] = (255,255,255)
                    # don't do any more operations until the second face is selected
                    opCool = CD * framerate
                    break
        else:
            failed = 1
            sortFaceDepth()
            for x in allFaces:
                if ((len(list(set(x).intersection(selectedTri))) == 2) & (len(x) == 3)) & isWithinPoly(pg.Vector2(pg.mouse.get_pos()),x):
                    failed = 0
                    
                    firstTri = selectedTri[:]
                    secondTri = x[:]
                    shared = list(set(secondTri).intersection(firstTri))

                    # find the non-shared points:
                    firstTri.remove(shared[0])
                    firstTri.remove(shared[1])
                    secondTri.remove(shared[0])
                    secondTri.remove(shared[1])
                    
                    # merge the non-shared points:
                    for i in range(len(allFaces)):
                        for j in range(len(allFaces[i])):
                            if allFaces[i][j] == secondTri[0]:
                                allFaces[i][j] = firstTri[0]
                            if allFaces[i][j] > secondTri[0]:
                                allFaces[i][j] -= 1

                    del colors[allFaces.index(selectedTri)]
                    allFaces.remove(selectedTri)
                    del colors[allFaces.index(x)]
                    allFaces.remove(x)

                    allPoints[firstTri[0]] = (allPoints[firstTri[0]] + allPoints[secondTri[0]]) / 2
                    move.pop(secondTri[0])
                    allPoints.pop(secondTri[0])

                    selectedTri = 0
                    opCool = CD * framerate
                    break
            if failed == 1:
                colors[allFaces.index(selectedTri)] = saveColor
                selectedTri = 0
                opCool = CD * framerate

    #Q adding/removing edges
    if pg.key.get_pressed()[pg.K_q] & (opCool <= 0):
        sortPointDepth(cam)
        if selectedPoint == 0:
            # find what point you are clicking
            for x in newPoints:
                if np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - transform(x)) < 15:
                    selectedPoint = x
                    opCool = CD * framerate
                    break
        else:
            failed = 1
            # find secondary point
            for x in allPoints:
                if np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - transform(x)) < 15:
                    pA = allPoints.index(x)
                    pB = allPoints.index(selectedPoint)
                    testEdges = [y for y in allFaces if all(z in (y + [y[0]]) for z in [pA,pB]) or all(z in (y + [y[0]]) for z in [pB,pA])]
                    testFaces = [y for y in allFaces if (pA in y) and (pB in y)]
                    
                    # either make or break an edge:
                    if len(testEdges) == 2: # MAKE
                        failed = 0
                        
                        # convoluted way to sort into a new face
                        facesHere = testEdges[:]

                        if all(z in (facesHere[0] + [facesHere[0][0]]) for z in [pB,pA]):
                            facesHere.reverse()
                        
                        # cycle pA to the front of the lists so they can be merged:
                        while facesHere[0][0] != pA:
                            facesHere[0].append(facesHere[0][0])
                            facesHere[0].pop(0)

                        while facesHere[1][0] != pA:
                            facesHere[1].append(facesHere[1][0])
                            facesHere[1].pop(0)
                        
                        if facesHere[0][-1] == pB:
                            facesHere.reverse()
                        
                        facesHere[0].pop(0)
                        facesHere[1].pop()
                        facesHere = facesHere[0] + facesHere[1]

                        # create the new face and remove its components:
                        newColor()
                        allFaces.append(facesHere)
                        del colors[allFaces.index(testEdges[0])]
                        allFaces.remove(testEdges[0])
                        del colors[allFaces.index(testEdges[1])]
                        allFaces.remove(testEdges[1])
                        
                        # prevent the new face from creating a "lone" point
                        loneTest = allFaces[-1][:]
                        if len(loneTest) != len(set(loneTest)):
                            while loneTest[0] != loneTest[2]:
                                loneTest.append(loneTest[0])
                                loneTest.pop(0)
                            
                            del allPoints[loneTest[1]]
                            for j in range(len(allFaces)):
                                for l in range(len(allFaces[j])):
                                    if allFaces[j][l] >= loneTest[1]:
                                        allFaces[j][l] -= 1
                            del loneTest[2]
                            del loneTest[1]

                        selectedPoint = 0
                        opCool = CD * framerate
                        if pg.key.get_pressed()[pg.K_LCTRL]:
                            print("COPY THAT")
                            # copy components to clipboard
                            truncPoints = [x[:] for x in allPoints[:]]
                            for x in truncPoints:
                                for i in range(len(x)):
                                    x[i] = int(x[i])
                            save = "[" + str(truncPoints[:]) + ", " + str(allFaces[:]) + ", " + str(colors[:]) + ", " + str(int(GAS*100)) + ", " + str(rf) + "]"
                            save = save.replace(" ", "")
                            pg.scrap.put_text(save)
                            opCool = CD * framerate
                        break

                    elif len(testFaces) == 1: # BREAK
                        failed = 0
                        cuttingFace = testFaces[0][:]

                        while cuttingFace[0] != pA:
                            cuttingFace.append(cuttingFace[0])
                            cuttingFace.pop(0)
                        
                        faceA = cuttingFace[:(cuttingFace.index(pB) + 1)]
                        faceB = [cuttingFace[0]] + cuttingFace[(cuttingFace.index(pB)):]

                        newColor(2)
                        allFaces.append(faceA)
                        allFaces.append(faceB)
                        del colors[allFaces.index(testFaces[0])]
                        allFaces.remove(testFaces[0])

                        selectedPoint = 0
                        opCool = CD * framerate

                        break

            if failed == 1:
                selectedPoint = 0
                opCool = CD * framerate
            
        orders = [0]

    ## PHYSICS (#P pause, #W add gas, #S remove gas)
    if pg.key.get_pressed()[pg.K_p] & (opCool <= 0):
        processing = not processing
        opCool = CD * framerate

    if processing:
        stress = [0 for i in allFaces]

        # allow some springiness from last frame
        for i in range(len(move)):
            move[i] *= 0.5

        # gas controller
        if pg.key.get_pressed()[pg.K_w]:
            GAS += 0.6

        if pg.key.get_pressed()[pg.K_s]:
            GAS -= 0.6
            if GAS < 0: GAS = 0

        # calculate edge springs
        for i in range(len(allFaces)):
            for l in range(len(allFaces[i])):
                diff = allPoints[allFaces[i][l]] - allPoints[allFaces[i][l-1]]
                if np.linalg.norm(diff) != 0:
                    target = [pg.Vector3(L*diff/np.linalg.norm(diff) - diff)]
                else:
                    target = [pg.Vector3(0,0,0.01)]

                # round()
                if round(sum(target,pg.Vector3(0,0,0))*50)/50 != [0,0,0]:
                    move[allFaces[i][l]] += target[0] * F
                    move[allFaces[i][l-1]] -= target[0] * F
                    if stressMode == 2:
                        stress[i] += np.abs(np.linalg.norm(target[0] * F))

        # force coplanarity, !apply gas!, and force regularity if on
        for i in range(len(allFaces)):
            # gas force applied to normals (like a balloon)
            face = list(allPoints[allFaces[i][l]] for l in range(len(allFaces[i])))
            normal = findNormal(allFaces[i])
            for x in allFaces[i]:
                move[x] -= normal * GAS
            
            # does not apply to triangles:
            if len(allFaces[i]) > 3:
                centroid = sum(face, pg.Vector3(0,0,0)) / len(face)
                for l in range(len(allFaces[i])):
                    # coplanarity force:
                    target = normal * np.dot((centroid - allPoints[allFaces[i][l]]),normal)
                    move[allFaces[i][l]] += target * FC
                    if stressMode == 3:
                        stress[i] += np.abs(np.linalg.norm(target * FC))

                    # regular faced force:
                    if rf:
                        r = L * 0.5 / np.sin(np.pi / len(allFaces[i]))
                        dist = allPoints[allFaces[i][l]] - centroid
                        if np.linalg.norm(dist) != 0:
                            target = (dist / np.linalg.norm(dist)) * (np.linalg.norm(dist) - r)
                        else:
                            target = pg.Vector3(0,0,0.01)
                        move[allFaces[i][l]] -= target * RF
                        if stressMode == 2:
                            stress[i] += np.abs(np.linalg.norm(target * RF))

        # EMERGENCY: automatically ends program if something gets too laggy
        if move[0][0] > 9999:
            running = 0
        
        # apply movements
        for i in range(len(allPoints)):
            allPoints[i] += move[i]

        # center shape again for good measure
        for x in allPoints:
            x -= sum(allPoints, pg.Vector3(0,0,0)) / len(allPoints)

    ## RENDERING

    # set up for rendering
    orders = [0]
    for i in range(len(allFaces)):
        if stressMode != 1:
            stress[i] *= 500
            if stress[i] > 255:
                stress[i] = 255
            stressIndicator = (stress[i], 255 - stress[i], 0)
            
            createPoly(stressIndicator,[allPoints[x] for x in allFaces[i]])
        else:
            createPoly(colors[i],[allPoints[x] for x in allFaces[i]])

    # sort the orders by depth and render one by one
    if orders != [0]:
        orders = sorted(orders, key= lambda x: -x[0])
        for i in range(len(orders)):
            pg.draw.polygon(screen, tuple(orders[i][1]), orders[i][2])
    orders = [0]

    if selectedPoint != 0:
        pg.draw.circle(screen, (255,255,255), pg.Vector2(transform(selectedPoint)), 5)

    ## GUI (#Y import screen, #T totem pole generator)
    # rf vs non-rf indicator (square vs rhombus)
    sw = screen.get_width()
    if rf: pg.draw.polygon(screen,(0,255,0),[(sw-10,10), (sw-10,25), (sw-25,25), (sw-25,10)])
    else: pg.draw.polygon(screen,(255,0,0),[(sw-10,10), (sw-20,20), (sw-35,20), (sw-25,10)])

    # pause indicator
    if not processing: pg.draw.polygon(screen,(120,120,120),[(sw-40,10), (sw-40,35), (sw-45,35), (sw-45,10)]); pg.draw.polygon(screen,(120,120,120),[(sw-53,10), (sw-53,35), (sw-58,35), (sw-58,10)])


    # info button
    pg.draw.circle(screen,(10,120,220),(30,30),15)
    pg.draw.circle(screen,(255,255,255),(22,30),2)
    pg.draw.circle(screen,(255,255,255),(30,30),2)
    pg.draw.circle(screen,(255,255,255),(38,30),2)

    # show the user tips if the button is pressed
    if (np.linalg.norm(pg.Vector2(pg.mouse.get_pos()) - pg.Vector2((30,30))) <= 15) & pg.mouse.get_just_pressed()[0]:
        if gui != 1: gui = 1
        else: gui = 0
    
    # open the relevant menus if Y or T are pressed
    if pg.key.get_pressed()[pg.K_y] & (opCool <= 0):
        if gui != 2: gui = 2
        else: gui = 0
        opCool = CD * framerate
    
    #T generate totem pole
    if pg.key.get_just_pressed()[pg.K_t] & (opCool <= 0):
        if gui != 3: gui = 3
        else: gui = 0
        opCool = CD * framerate

    # info GUI
    if gui == 1:
        text = "INFO:" \
        "\nThis is intended to be a polyhedron constructor / viewer." \
        "\nTo save your work, you must copy the polyhedron to your clipboard (X), " \
        "\nthen paste it into the import menu (Y) of any future instances." \
        "\n\nPress ESC to close the program. If it closed on its own, there was a fatal error." \
        "\n\nVIEWPORT:" \
        "\nClick and drag to pan in 3D space, and use I/O to zoom in and out." \
        "\nPress 1/2/3 to change viewing modes:" \
        "\n     1: Normal-colored" \
        "\n     2: Edge-stress" \
        "\n     3: Coplanarity-stress" \
        "\nC: Color faces in a gradiant based on distance to the camera" \
        "\nR: Toggle faces attempting to approach regular angles" \
        "\nW/S: Change \"gas\" pressure (normal force on every face)" \
        "\nJ+L: Reset to tetrahedron" \
        "\n\nOPERATIONS:" \
        "\nA/D: Augment / diminish a pyramid" \
        "\n     - Select one face / pyramid point" \
        "\nQ: Add or remove an edge to merge or break faces" \
        "\n     - Select two points on the same face" \
        "\nE: Perform a disphenoid swap" \
        "\n     - Select two adjacent triangles" \
        "\nF: Fold & glue two triangles together" \
        "\n     - Ditto" \
        "\n(\"select\" as in press a key while the mouse is nearest the desired part)" \
        "\n\nADVANCED:" \
        "\nA + CTRL: Excavate a pyramid" \
        "\nT: Create a \" totem pole \" of a polyhedron (also pasted in Y menu)" \
        "\nK: Delete a face" \
        "\nM: Merge two points" \
        "\nU: Invert every face" \
        "\n(these last three operations are typically useless and will destroy" \
        "\nyour polyhedron unless you are trying to make a stewart toroid)"
        
        text = FONT.render(text, True, (200,200,200))
        screen.blit(text, (60,60))

    # import GUI
    if gui == 2:
        menu = pg.Rect(0,0,300,110)
        menu.center = (screen.get_width() / 2,screen.get_height() / 2)
        pg.draw.rect(screen,(50,50,50),menu)
        
        text = "Press [0] to import from clipboard." \
        "\nIf nothing happens, you do not" \
        "\nhave the right thing copied." \
        "\n\nPress Y to cancel."

        text = FONT.render(text, True, (200,200,200))
        screen.blit(text, (screen.get_width() / 2 - 140,screen.get_height() / 2 - 43))

        if pg.key.get_just_pressed()[pg.K_0]:
            try:
                data = eval(pg.scrap.get_text())
                if isinstance(data, list):
                    selectedTri = 0
                    selectedPoint = 0
                    # loads a precise saved polyhedron if it's valid
                    if not isinstance(data[0], int):
                        resetToTet()
                        allPoints = [pg.Vector3(x) for x in data[0]]
                        move = [pg.Vector3(0,0,0) for i in allPoints]
                        allFaces = data[1]
                        colors = data[2]
                        GAS = data[3] / 100
                        rf = data[4]
                        gui = 0

                    else: # builds a totem pole otherwise
                        resetToTet()
                        rings = buildPointsAndRings(data[0], data[1])
                        allPoints = rings[1]
                        rings = rings[0]
                        
                        allFaces = buildFaces(data[0], rings, data[1], data[2])
                        colors = []
                        newColor(len(allFaces))
                        move = [pg.Vector3(0,0,0) for i in allPoints]
                        gui = 0

            except:
                print("invalid load")

    if gui == 3:
        menu = pg.Rect(0,0,432,200)
        menu.center = (screen.get_width() / 2,screen.get_height() / 2)
        pg.draw.rect(screen,(50,50,50),menu)
        
        text = "Makes a \"totem pole\" and copies to your clipboard." \
        "\nChange the first number to change the symmetry." \
        "\n\nSelect the top figure by doing one of the following:" \
        "\n          [1] then select a point with" \
        "\n          [2] then select two faces around an edge" \
        "\n          [3] then select a face" \
        "\n          (select as in press [E] while hovering over)" \
        "\n\nPress T to cancel."

        text = FONT.render(text, True, (200,200,200))
        screen.blit(text, (screen.get_width() / 2 - 205,screen.get_height() / 2 - 88))

        # sets the operation mode
        if pg.key.get_just_pressed()[pg.K_1]:
            gui = -1
            opCool = 100000 * framerate
        if pg.key.get_just_pressed()[pg.K_2]:
            selectedTri = 0
            gui = -2
            opCool = 100000 * framerate
        if pg.key.get_just_pressed()[pg.K_3]:
            gui = -3
            opCool = 100000 * framerate

    # restricts the framerate- dt is delta time, though it isn't currently needed
    opCool -= 1
    pg.display.flip()
    dt = clock.tick(framerate) / 1000
pg.quit()