# Changelog

## [2.5.0] - 2026-12-09

### Added
- Dragging in the node list draws a marquee box that selects the rows it covers; hold Shift to add to the selection and Ctrl to remove what the box covers
- Clicking empty space in the node list deselects everything
- Ctrl+Wheel over the type list scrolls the rows horizontally when node labels are wider than the list

### Fixed
- Compact node labels now abbreviate non-Latin scripts correctly, keep emoji and accented characters intact, and split labels on full-width punctuation

## [2.4.0] - 2026-12-07

### Added
- Interactive scrollbars on the minimap, so the map can be panned directly while zoomed in
- Reroutes are listed as their own group in the type list and can be expanded, filtered, searched, and selected like node types
- Quick filter chips above the node list for selected, in-view, muted, and unlinked nodes, combining with the search query
- Search options for exact match, case sensitivity, and matching on node labels only
- A Panel Background color in the Theme settings, separate from the minimap background
- Muted and unlinked indicators on type list rows
- A node list options button

### Changed
- Considerably faster panning and navigation on large node trees
- Nodemap settings moved from the header popup to the Node Editor sidebar
- The total node count now shows `selected / total (filter)`
- Double-clicking a node group in the Type list opens it
- The Nodemap toggle button icon adapts to light themes

### Fixed
- Opening, creating, or reverting a file now frames the new node tree instead of keeping the previous view, search, and filters
- Switching to a different node tree no longer flashes the previous tree's map, and the new tree's map appears right away instead of after a short blank pause
- Zooming out now works on node trees that extend beyond the minimum node scale
- Linear and vignette backgrounds now blend correctly and stay within the node map area instead of covering the whole panel
- Minimap button icons no longer show up as images in Image Texture nodes and other Image selectors
- Switching back to a node tree restores the view you left it with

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
