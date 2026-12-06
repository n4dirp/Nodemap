# Changelog

## [Unreleased]

### Added
- Interactive scrollbars on the minimap while zoomed in: drag the thumb or click the trough to pan the map, with hover feedback
- Double-clicking a group node row in the type list selects the node and opens it for editing
- Node rows in the type list now show dimmed `[M]` and `[U]` markers next to their names for muted and unlinked nodes, and group headers show those markers when every node in the group shares them
- Reroutes now appear in the type list as their own group, with counts, and can be expanded, filtered, searched, and selected like other node types
- Quick filter chips above the node list to narrow it to selected, in-view, muted, and unlinked nodes, composing with the search query
- Filter Chips toggle in the list popover, with a checkable entry for each filter
- Exact Match and Case Sensitive search options in the list popover
- Labels Only search option in the list popover to match node labels instead of node names
- A translucent background behind the node list, search bar, and buttons that hides nodes underneath them
- The Minimap toggle now switches to a dark icon on light themed buttons
- A Layout panel in the Node Editor sidebar with the dock mode and position options
- Panel Background option in the Theme settings to color the area around the node map separately from the node background

### Changed
- The node map and the node list outlines now light up only while the cursor works over their own area, or while one of them is being panned, scrolled, or resized, and dim otherwise
- Minimap and node list scrollbars now grow as the cursor nears them from the content side, instead of only once it is already over the bar
- Compact node labels now follow the same style as Blender's compact sidebar tabs: multi-word labels show the first letter of their first two words, single-word labels their first two letters, so `Reroute` shows as `Re` and `Name` as `Na`
- Improved minimap responsiveness on large node trees: the tree is now re-read only when it changes instead of on every frame
- The node map now refreshes once a node drag, link, or selection gesture ends instead of recompiling mid-gesture, so editing large trees stays smooth
- Wheel scrolling and middle-drag panning now apply only over the node list rows, not over its toolbar or filter chips
- The Unlinked filter and `[U]` marker now find nodes with no outgoing links, including dead ends with connected inputs, instead of only fully isolated nodes
- Quick filter chips are now separate rounded buttons with a gap between them instead of one joined bar
- In a narrow toolbar, the search bar and list buttons that no longer fit are hidden instead of stretching or overlapping
- The node list font size is now fixed to the standard size; the Font Size setting was removed and is ignored
- The node list options now open in a popover with collapsible sections that stays open while adjusting them
- The node count is back in the bottom-right corner of the minimap, with an outline to match the other overlay text, and reads `selected / total` while nodes are selected; frames and reroutes are counted too
- Move Nodemap settings from header popup to the node editor sidebar
- Zoom buttons now sit to the left of the Follow View button in the minimap button row
- The list toggle, search bar, and type-list options now sit in a toolbar above the node list

### Fixed
- Toggling the node list and toggling it back now returns the map to exactly the framing it had before, instead of leaving it slightly zoomed in each time
- Clicking a row in the node list right after changing a display setting no longer raises an error
- Changing the Sort option in the node list options now re-sorts the list right away
- The Shortcuts section in the preferences now shows the actual Ctrl+M binding instead of an empty list, and offers Restore only when the binding is missing
- A newly opened Node Editor no longer picks up the zoom, pan, search, and filters of the editor it replaced
- Reloading or updating the add-on no longer leaves stale timers, log handlers, or icon textures behind
- Frame All no longer shows scrollbars over a few pixels after toggling the node list, which forced a second Frame All to hide them
- Frame All and Frame Selected no longer jiggle the map when the view is already framed, and repeated Frame Selected no longer creeps the zoom out step by step
- Hovering the minimap's resize border no longer also lights up the scrollbar underneath it, which could show a resize cursor and a scrollbar hover at the same time along the panel's right and bottom edges
- Minimap scrollbars now keep panning the node editor once the map reaches its edge with Follow View on, instead of stopping dead at the end of the track
- Clicking a row in the node list now updates the selection highlight right away, instead of sometimes staying stale until the mouse moves over another row
- Adding, moving, or selecting nodes in the node editor now updates the minimap on its own, instead of sometimes staying stale until the pointer moves again
- Selecting a type group in the node list, such as Reroute, now selects only that group instead of also dragging in overlapping frames, and no longer takes about a second
- The Muted quick filter now lists only nodes that are actually muted, instead of also including hidden nodes
- Zooming out now works on node trees large enough that the whole tree fits below the minimap's minimum node scale, instead of stopping at the frame-all extent
- A short minimap no longer lets a top-placed node list overlap its buttons and content: the minimap now keeps a taller minimum height while the list is on top, and the filter chips hide first when the list strip is too short
- The In View filter now narrows reroutes in the node list to the ones in view instead of listing every reroute
- The In View filter now narrows only the node list and no longer dims or hides nodes, reroutes, or wires on the minimap
- Reroutes now match the Muted, Unlinked, and Selected filters and the search query like other nodes, dimming with their wires when they do not match
- Clicking a type in the node list now selects only the nodes shown by the active filter chips and search query when Group by Type is on
- Filter chips now keep their themed background, hover, and active states across the whole row
- Gradient backgrounds now stay behind the nodes instead of covering the whole panel when the type list is open
- The search pill now centers on the panel when the type list sits at the top
- Clicks on panel padding and type-list gutters no longer move the node editor view
- Node color changes now refresh on the minimap instead of keeping the previous color
- Wires now follow nodes when a node is collapsed or a socket is hidden, instead of staying at their old positions while the selected-wire highlight moved
- Wires no longer shift out of line with the nodes after moving a node and then changing the selection, muting, recoloring, or relabelling something else
- Opening, reverting, or creating a file now resets the minimap to frame the new node tree, instead of keeping the previous file's zoom, pan, search, and filters

## [2.3.0] - 2026-11-09

### Added
- Added Zoom control overlays to the minimap
- Added a Reserve Space option that keeps the framed minimap view clear of the overlays

### Fixed
- Minimap buttons no longer overlap the type list when the List Toggle button is hidden
- The type list now shrinks with the Node Editor so it always leaves room for the nodes in the minimap

### Changed
- Updated icons, panel layout and option texts.

## [2.2.0] - 2026-10-23

### Added
- Added a Follow View toggle button 

### Changed
- Frame Selected stays available with Follow View and frames the selected nodes in the editor
- Node and frame names on the minimap now use outlined text
- Dragging the minimap now tracks the cursor more tightly

### Fixed
- Frame All and Frame View now work while Follow View is enabled
- The type list search bar follows the system keyboard layout

## [2.1.0] - 2026-10-19

### Added
- Added support for draw Zone Fills (simulation, repeat, for-each, and closure)
- Added a dedicated minimap size used while the type list is open
- Added an Auto-Hide option that hides the minimap buttons when the pointer moves away

### Changed
- Improved button icons
- Expanded Blender version compatibility to 4.4+


## [2.0.0] - 2026-09-15

### Added
- Added an interactive type list (T) and a search bar to filter nodes (Ctrl+F)
- Added presets that save and restore all nodemap options
- Added new dock positions, a Floating mode, and drag-and-snap to editor borders
- Added configurable left and right mouse drag actions, including Frame Region in the minimap or editor
- Added a right-click menu on the minimap buttons to toggle their options
- Added a Frame Selected Nodes button to the minimap
- Improved wire visualization with selection highlighting, curved links, and dashes for field/modifier sockets
- Added single-color, linear-gradient, and vignette backgrounds for the minimap
- Added smooth animations for frame actions
- Added Auto Zoom option to keep the minimap zoom stable when the node layout changes
- Added group markers beneath group nodes

### Changed
- Improved performance on large graphs and when several minimaps share the same tree
- Added per-tree minimap views that restore the previous pan and zoom
- Moved all extension options to the addon preferences
- Type list selections now apply on click instead of release
- Frame Selected now adjusts the zoom to fit multiple nodes or a frame
- Frame menu buttons now animate like the minimap buttons when animations are on
- Improved minimap node labels to match the editor titles

### Fixed
- Fixed node selections triggering a full EEVEE material rebuild
- Fixed minimap redraws refreshing all open Node Editors instead of only the interacted one
- Fixed scrollbars showing even when nodes fit within the visible area

## [1.5.0] - 2026-08-14

### Added
- Active View Fill theme option to highlight the active view rect with a customizable color

## [1.4.1] - 2026-08-14

### Added
- Node Borders toggle to show or hide node selection and active borders

### Fixed
- Node borders no longer hidden on small nodes, so selection and active state stay visible regardless of node size
- Node label initials now show every word's initial instead of limiting to the first two

## [1.4.0] - 2026-07-28

### Added
- Toggle Nodemap shortcut (Ctrl+M)
- Frame View shortcut (Shift+Home)

### Changed
- Moved advanced options from popup panel to the addon preferences
- Nodemap overlay is now hidden by default in new editors
- Pan animation is now disabled when the Reduce Motion option is enabled

### Fixed
- Node label initials now display only alphanumeric characters
- Node sizes don't update when expanding node properties
- Fixed the Nodemap toggle button status when the editor is empty
- Fixed map interaction cancellation when the editor overlays are hidden

## [1.3.0] - 2026-07-11

### Added
- Smooth pan animation when paning the view
- Added Frame View button to the minimap

### Fixed
- Node collapse, expand, and resize not updating in the minimap
- Resize handles when it hit the max region width
- Fixed panel margins under different editor layouts

## [1.2.0] - 2026-07-07

### Added
- Frame View operator
- Viewport overlay with customizable color and toggle
- Update Delay setting to control minimap refresh responsiveness

### Fixed
- Performance: Implemented batch GPU shaders and tree fingerprint caching
- Interactive minimap failing to start in existing node editors
- Frame label sizing more uniform over zoom level

## [1.1.1] - 2026-07-04

### Fixed
- Fix node editor display being clipped after using the minimap on systems using OpenGL

## [1.1.0] - 2026-07-04

### Added
- Add operator to frame all nodes
- Add node socket indicators and improve wire positioning
- Add `Follow View` option for automatic panning
- Add custom background color

### Fixed
- Fix active view mapping with Blender UI scale
