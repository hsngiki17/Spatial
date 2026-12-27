### Site rules for columns, walls and slabs (sample)

*On a real site, this would be the client's own specification. This is a short, made-up version for the demo.*\
*The assistant looks up these rules to answer questions like "Can we pour the slab?", and names the section it used.*\
*The code keeps its own limits in `core/`, so editing this file doesn't change any status.*

#### 1. Scope

Applies to the reinforced concrete frame: columns (codes C-), walls (W-) and slabs (S-).
Each element is checked against the design by comparing a 3D scan of the site with its designed box.

#### 2. Position tolerance

The average distance between an element's scanned surface (column, wall or slab) and its
designed position must not exceed 20 mm. This position tolerance applies to every element.
An element over 20 mm is out of tolerance. No work that bears on it, such as a slab pour above it,
may start until a structural engineer has reviewed it.

#### 3. Remedial action for out-of-tolerance elements

Up to 50 mm average deviation, the engineer may accept the element with a written assessment.
Over 50 mm, the element is normally demolished and recast, unless the engineer approves a
strengthening design. Every decision is recorded against the element's code.

#### 4. Completeness

An element counts as built when at least 80% of its designed surface is covered by the scan.
Between 20% and 80% it is in progress, for example a partly poured slab. Under 20% it is not built.

#### 5. Cracks

A photo tile with a crack probability above 0.5 is a suspected crack. Every suspected crack must be
inspected in person within 48 hours of the photo, and its width recorded. Cracks wider than 0.3 mm
in a structural element are referred to the structural engineer.

#### 6. Slab pour

A slab may be poured only when every column and wall that supports it is built and within
position tolerance, and none of them has an unresolved suspected crack.

#### 7. Sign-off of a level

A level is signed off when all of its elements are built, none is out of tolerance, there are no
unresolved suspected cracks, and the latest scan is no more than 7 days old.

#### 8. Scan frequency and alignment

Scan the site at least every 14 days, and before every slab pour. Each scan is aligned to the
design before the two are compared. Alignment hides an error shared by the whole building, so the
building's overall position is checked separately against the site's survey control points.
