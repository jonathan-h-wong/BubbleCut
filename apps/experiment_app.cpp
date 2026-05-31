// =============================================================================
// experiment_app.cpp
//
// Interactive experiment window for BubbleCut algorithm prototyping.
//
// Scene
//   • A ring of N_SCENE_CIRCLES circles is initialised at startup, densely
//     packed (adjacent circles just touching) and centred in the window.
//   • Each circle carries an outward radial normal and a tangent.
//     The normal arrow is rendered at length r; the tangent segment at 2r.
//   • A single "cursor circle" (same radius) is parented to the mouse.
//
// Controls
//   • Move the mouse to drag the cursor circle around the scene.
//   • The system cursor is hidden; the cursor circle is drawn in its place.
//   • Press ESC or close the window to quit.
//
// Libraries: GLFW 3 + ImGui (OpenGL 3 backend) + GLM — same stack as the
// dynamic_foam project this was modelled after.
// =============================================================================

#include <GLFW/glfw3.h>

// GL_CLAMP_TO_EDGE is OpenGL 1.2+; the Windows SDK gl.h only covers 1.1.
#ifndef GL_CLAMP_TO_EDGE
#  define GL_CLAMP_TO_EDGE 0x812F
#endif

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// =============================================================================
// Constants
// =============================================================================

static constexpr int   WINDOW_W        = 1280;
static constexpr int   WINDOW_H        = 720;
static constexpr float CX              = WINDOW_W * 0.5f;   // window centre X
static constexpr float CY              = WINDOW_H * 0.5f;   // window centre Y

// Scene ring — 32 circles, overlapping so they form a connected complex.
// Dense-pack (just-touching) ring radius: r / sin(π/N).
// Shrinking by (1 - OVERLAP) pulls centres inward so neighbours overlap by
// OVERLAP * r on each side (i.e. centre distance = 2r * (1 - OVERLAP)).
static constexpr int   N_SCENE_CIRCLES = 32;
static constexpr float SCENE_CIRCLE_R  = 26.f;   // radius of each scene circle (px)
static constexpr float OVERLAP         = 0.30f;  // fractional overlap (0 = touching, 1 = fully coincident)
// sin(π/32) ≈ 0.09802
static constexpr float RING_RADIUS     = SCENE_CIRCLE_R * (1.f - OVERLAP) / 0.09802f;
static constexpr int   CIRCLE_SEGMENTS = 48;      // draw-list triangle fan resolution

// Arrowhead geometry for the normal vector
static constexpr float ARROW_HEAD_LEN  = 8.f;    // length of arrowhead barbs (px)
static constexpr float ARROW_HEAD_HALF = 4.f;    // half-width of arrowhead base (px)

// Colours (RGBA bytes)
static constexpr ImU32 COL_BG             = IM_COL32( 16,  18,  28, 255);
static constexpr ImU32 COL_RING_FILL      = IM_COL32( 55, 110, 210, 200);
static constexpr ImU32 COL_RING_OUTLINE   = IM_COL32(150, 195, 255, 255);
static constexpr ImU32 COL_RING_CENTER    = IM_COL32(200, 230, 255, 180);
static constexpr ImU32 COL_NORMAL         = IM_COL32(255, 230,  60, 255);  // yellow
static constexpr ImU32 COL_TANGENT        = IM_COL32( 80, 220, 140, 255);  // green
static constexpr ImU32 COL_CURSOR_FILL    = IM_COL32(210,  70,  70, 210);
static constexpr ImU32 COL_CURSOR_OUTLINE = IM_COL32(255, 150, 150, 255);
static constexpr ImU32 COL_CURSOR_CENTER  = IM_COL32(255, 200, 200, 200);
static constexpr ImU32 COL_CURSOR_NORMAL  = IM_COL32(255, 180,  50, 255);
static constexpr ImU32 COL_CURSOR_TANGENT = IM_COL32( 60, 200, 110, 255);
static constexpr ImU32 COL_ADJACENCY_EDGE  = IM_COL32(255, 255, 255,  55);  // faint white overlap edges
static constexpr ImU32 COL_COLLIDED_FILL   = IM_COL32(220,  60, 220, 210);  // magenta — cursor collision hit
static constexpr ImU32 COL_COLLIDED_OUTLINE= IM_COL32(255, 150, 255, 255);
static constexpr ImU32 COL_TANGENT_FILL    = IM_COL32(230, 130,  20, 210);  // orange — tangent-cull candidate
static constexpr ImU32 COL_TANGENT_OUTLINE = IM_COL32(255, 200,  80, 255);

// =============================================================================
// Data
// =============================================================================

struct Circle2D {
    int   id;         // unique scene identifier (recycled on deletion)
    float x, y;       // centre position (screen pixels)
    float r;          // radius (screen pixels)
    float nx, ny;     // outward unit normal (radial direction from ring centre)
    // Tangent is the CCW perpendicular: (-ny, nx)
};

// ---------------------------------------------------------------------------
// IdPool — hands out the smallest available integer ID, recycles on deletion.
// ---------------------------------------------------------------------------
struct IdPool {
    int next_id = 0;
    std::priority_queue<int, std::vector<int>, std::greater<int>> recycled;

    int  allocate() {
        if (!recycled.empty()) { int id = recycled.top(); recycled.pop(); return id; }
        return next_id++;
    }
    void release(int id) { recycled.push(id); }
};

// ---------------------------------------------------------------------------
// SpatialHash — flat grid with cell_size = 2r, insert/query by circle centre.
//
// Cell key packs two int32s into a uint64 using two's-complement bit patterns
// so negative cell coordinates work without any offset bias.
// Each cell stores a list of circle IDs whose centres fall in that cell.
// Overlap candidates are found by querying the 3×3 neighbourhood.
// ---------------------------------------------------------------------------
struct SpatialHash {
    float cell_size;  // set to 2 * SCENE_CIRCLE_R
    std::unordered_map<uint64_t, std::vector<int>> cells;

    static uint64_t makeKey(int ix, int iy) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(ix)) << 32)
             |  static_cast<uint64_t>(static_cast<uint32_t>(iy));
    }
    std::pair<int,int> cellOf(float x, float y) const {
        return { static_cast<int>(std::floor(x / cell_size)),
                 static_cast<int>(std::floor(y / cell_size)) };
    }

    void insert(int id, float x, float y) {
        auto [ix, iy] = cellOf(x, y);
        cells[makeKey(ix, iy)].push_back(id);
    }
    void remove(int id, float x, float y) {
        auto [ix, iy] = cellOf(x, y);
        auto  key     = makeKey(ix, iy);
        auto  it      = cells.find(key);
        if (it == cells.end()) return;
        auto& v = it->second;
        v.erase(std::remove(v.begin(), v.end(), id), v.end());
    }
    void clear() { cells.clear(); }

    // Returns all IDs in the 3×3 neighbourhood of (x,y).
    std::vector<int> queryNeighbourhood(float x, float y) const {
        auto [cx, cy] = cellOf(x, y);
        std::vector<int> out;
        for (int di = -1; di <= 1; ++di)
            for (int dj = -1; dj <= 1; ++dj) {
                auto it = cells.find(makeKey(cx + di, cy + dj));
                if (it != cells.end())
                    out.insert(out.end(), it->second.begin(), it->second.end());
            }
        return out;
    }
};

// ---------------------------------------------------------------------------
// AdjacencyLists — ONE graph representing the whole scene complex.
//   adj[id] = list of overlapping circle IDs for circle `id`.
//   Two circles are adjacent when centre distance < r_a + r_b.
//   Both directed entries are stored so each node can enumerate neighbours.
//   The number of "adjacency lists" reported in the HUD is the number of
//   connected components in this graph (starts at 1 for a single ring).
// ---------------------------------------------------------------------------
using AdjacencyLists = std::unordered_map<int, std::vector<int>>;

// Build the scene adjacency graph from the spatial hash.
static AdjacencyLists buildAdjacency(
    const std::unordered_map<int, Circle2D>& circles,
    const SpatialHash&                       hash)
{
    AdjacencyLists adj;
    for (const auto& [id, _] : circles) adj[id] = {};

    for (const auto& [id, c] : circles) {
        for (int other_id : hash.queryNeighbourhood(c.x, c.y)) {
            if (other_id >= id) continue;   // process each pair once
            const Circle2D& oc = circles.at(other_id);
            const float dx = c.x - oc.x, dy = c.y - oc.y;
            if (dx*dx + dy*dy < (c.r + oc.r) * (c.r + oc.r)) {
                adj[id].push_back(other_id);
                adj[other_id].push_back(id);
            }
        }
    }
    return adj;
}

// Count connected components in the adjacency graph via BFS.
static int countComponents(const AdjacencyLists& adj) {
    std::unordered_map<int, bool> visited;
    visited.reserve(adj.size());
    for (const auto& [id, _] : adj) visited[id] = false;

    int components = 0;
    for (const auto& [start, _] : adj) {
        if (visited[start]) continue;
        ++components;
        std::queue<int> q;
        q.push(start);
        visited[start] = true;
        while (!q.empty()) {
            int cur = q.front(); q.pop();
            for (int nb : adj.at(cur)) {
                if (!visited[nb]) { visited[nb] = true; q.push(nb); }
            }
        }
    }
    return components;
}

// ---------------------------------------------------------------------------
// Incremental scene-graph mutation helpers
// ---------------------------------------------------------------------------

// Remove a circle from every data structure and recycle its ID.
static void removeCircle(int id,
    std::unordered_map<int, Circle2D>& circles,
    SpatialHash&                       hash,
    AdjacencyLists&                    adj,
    IdPool&                            pool)
{
    const Circle2D& c = circles.at(id);
    hash.remove(id, c.x, c.y);
    // Erase back-references from neighbours
    for (int nb_id : adj.at(id)) {
        auto& nbList = adj.at(nb_id);
        nbList.erase(std::remove(nbList.begin(), nbList.end(), id), nbList.end());
    }
    adj.erase(id);
    circles.erase(id);
    pool.release(id);
}

// Insert a new circle (id field ignored on input; assigned here) into every
// data structure and wire up its adjacency edges.
static void insertCircle(Circle2D c,
    std::unordered_map<int, Circle2D>& circles,
    SpatialHash&                       hash,
    AdjacencyLists&                    adj,
    IdPool&                            pool)
{
    const int id = pool.allocate();
    c.id = id;
    circles[id] = c;
    hash.insert(id, c.x, c.y);
    adj[id] = {};
    // Connect to every overlapping neighbour already in the hash
    for (int nb_id : hash.queryNeighbourhood(c.x, c.y)) {
        if (nb_id == id) continue;
        const Circle2D& nb = circles.at(nb_id);
        const float dx = c.x - nb.x, dy = c.y - nb.y;
        if (dx*dx + dy*dy < (c.r + nb.r) * (c.r + nb.r)) {
            adj[id].push_back(nb_id);
            adj[nb_id].push_back(id);
        }
    }
}

// =============================================================================
// Helpers
// =============================================================================

static void glfwErrorCallback(int error, const char* description) {
    std::cerr << "[GLFW] Error " << error << ": " << description << "\n";
}

/// Draw a filled circle + outline + small centre dot using ImDrawList.
static void drawCircle(ImDrawList* dl,
                       float cx, float cy, float r,
                       ImU32 fill_col, ImU32 outline_col, ImU32 center_col,
                       float outline_thickness = 1.5f,
                       float center_dot_r      = 3.f)
{
    dl->AddCircleFilled(ImVec2(cx, cy), r,             fill_col,    CIRCLE_SEGMENTS);
    dl->AddCircle      (ImVec2(cx, cy), r,             outline_col, CIRCLE_SEGMENTS, outline_thickness);
    dl->AddCircleFilled(ImVec2(cx, cy), center_dot_r,  center_col,  16);
}

/// Draw an arrow from (ox,oy) in direction (dx,dy) with given length.
static void drawArrow(ImDrawList* dl,
                      float ox, float oy,
                      float dx, float dy,   // unit direction
                      float length,
                      ImU32 col,
                      float thickness = 1.5f)
{
    const float tx = ox + dx * length;
    const float ty = oy + dy * length;
    dl->AddLine(ImVec2(ox, oy), ImVec2(tx, ty), col, thickness);

    // Arrowhead: two barb lines going back from the tip
    // Perpendicular to direction
    const float px = -dy;
    const float py =  dx;
    const float bx = tx - dx * ARROW_HEAD_LEN;
    const float by = ty - dy * ARROW_HEAD_LEN;
    dl->AddLine(ImVec2(tx, ty), ImVec2(bx + px * ARROW_HEAD_HALF, by + py * ARROW_HEAD_HALF), col, thickness);
    dl->AddLine(ImVec2(tx, ty), ImVec2(bx - px * ARROW_HEAD_HALF, by - py * ARROW_HEAD_HALF), col, thickness);
}

/// Draw the normal arrow and tangent segment for a circle.
/// Normal arrow: from centre, length r, in (nx,ny) direction.
/// Tangent segment: centred at circle centre, perpendicular to normal, length 2r.
static void drawNormalAndTangent(ImDrawList* dl, const Circle2D& c,
                                  ImU32 normal_col, ImU32 tangent_col)
{
    // Tangent direction (CCW perpendicular to normal)
    const float tx = -c.ny;
    const float ty =  c.nx;

    // Normal arrow (length = r)
    drawArrow(dl, c.x, c.y, c.nx, c.ny, c.r, normal_col, 1.5f);

    // Tangent segment (length = 2r, centred at circle centre)
    const float half = c.r; // half of diameter
    dl->AddLine(ImVec2(c.x - tx * half, c.y - ty * half),
                ImVec2(c.x + tx * half, c.y + ty * half),
                tangent_col, 1.5f);
}

// =============================================================================
// main
// =============================================================================

int main() {
    // -------------------------------------------------------------------------
    // GLFW initialisation
    // -------------------------------------------------------------------------
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::cerr << "Failed to initialise GLFW\n";
        return -1;
    }

    // Request OpenGL 3.0 core (minimum required by ImGui's GL3 backend)
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

    GLFWwindow* window = glfwCreateWindow(
        WINDOW_W, WINDOW_H,
        "BubbleCut – Experimental Scene",
        nullptr, nullptr);

    if (!window) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // enable vsync

    // Hide the OS cursor — the cursor circle takes its place
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_HIDDEN);

    // -------------------------------------------------------------------------
    // ImGui initialisation
    // -------------------------------------------------------------------------
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange; // we manage the cursor
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 130");

    // -------------------------------------------------------------------------
    // Scene state — wrapped in a reset lambda so the HUD button can replay it.
    // -------------------------------------------------------------------------
    IdPool idPool;
    std::unordered_map<int, Circle2D> sceneCircles;
    SpatialHash spatialHash{ 2.f * SCENE_CIRCLE_R };
    AdjacencyLists adjacency;
    std::unordered_set<int> originalIds;   // IDs belonging to the initial ring

    auto resetScene = [&]() {
        // Wipe existing state
        sceneCircles.clear();
        spatialHash.clear();
        adjacency.clear();
        originalIds.clear();
        idPool = IdPool{};

        sceneCircles.reserve(N_SCENE_CIRCLES);
        for (int i = 0; i < N_SCENE_CIRCLES; ++i) {
            const float theta = (glm::two_pi<float>() / N_SCENE_CIRCLES) * static_cast<float>(i);
            const float nx    = std::cos(theta);
            const float ny    = std::sin(theta);
            const int   id    = idPool.allocate();
            sceneCircles[id]  = { id,
                                  CX + RING_RADIUS * nx,
                                  CY + RING_RADIUS * ny,
                                  SCENE_CIRCLE_R,
                                  nx, ny };
            spatialHash.insert(id, sceneCircles[id].x, sceneCircles[id].y);
            originalIds.insert(id);
        }
        adjacency = buildAdjacency(sceneCircles, spatialHash);
    };

    resetScene();  // initial build

    // Cursor circle — position and normal updated from mouse each frame.
    // The cursor circle is NOT part of the scene map and has id = -1.
    Circle2D cursorCircle{ -1, CX, CY, SCENE_CIRCLE_R, 1.f, 0.f };

    bool  prevLeftDown = false;  // edge-detect for click
    bool  cutOnClick   = true;   // true = click-activated, false = purely geometric

    // -------------------------------------------------------------------------
    // Main loop
    // -------------------------------------------------------------------------
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        // Close on ESC
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(window, GLFW_TRUE);

        // -- Begin ImGui frame --
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // Parent the cursor circle to the current mouse position.
        // Normal = unit vector from window centre to cursor (radial outward).
        cursorCircle.x = io.MousePos.x;
        cursorCircle.y = io.MousePos.y;
        {
            const float dx = cursorCircle.x - CX;
            const float dy = cursorCircle.y - CY;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len > 0.5f) {
                cursorCircle.nx = dx / len;
                cursorCircle.ny = dy / len;
            }
        }

        // ---------------------------------------------------------------
        // Cursor collision detection ("cutting" condition):
        // Condition 1 (negative-side):  dot(cursor_pos - circle_pos, circle_normal) < 0
        // Condition 2 (inside):         dist(cursor, circle) < circle.r
        // Cutting is only executed on a fresh left-click (leading edge),
        // so the blade must be re-positioned between cuts.
        // ---------------------------------------------------------------
        const bool leftDown  = io.MouseDown[0] && !io.WantCaptureMouse;
        const bool leftClick = leftDown && !prevLeftDown;  // leading-edge detect
        prevLeftDown = leftDown;

        std::vector<Circle2D> collidedCircles;
        for (const auto& [id, c] : sceneCircles) {
            const float dx          = cursorCircle.x - c.x;
            const float dy          = cursorCircle.y - c.y;
            const float dist        = std::sqrt(dx*dx + dy*dy);
            const bool negativeSide = (dx * c.nx + dy * c.ny) < 0.f;
            const bool insideCircle = dist < c.r;
            if (negativeSide && insideCircle)
                collidedCircles.push_back(c);
        }

        // Only cut on a fresh click (click mode) or immediately on geometric hit (geometric mode)
        const bool doCut = !collidedCircles.empty() && (cutOnClick ? leftClick : true);

        // Per-frame secondary preview: non-original circles whose centre lies
        // inside the blade circle (centre filter).
        std::unordered_set<int> tangentCullSet;  // reused as secondarySet for highlighting
        {
            std::unordered_set<int> collidedIds;
            for (const Circle2D& c : collidedCircles) collidedIds.insert(c.id);
            const float bladeX = cursorCircle.x, bladeY = cursorCircle.y, bladeR = cursorCircle.r;
            for (int cid : spatialHash.queryNeighbourhood(bladeX, bladeY)) {
                if (originalIds.count(cid) || collidedIds.count(cid)) continue;
                const Circle2D& sc = sceneCircles.at(cid);
                const float dx = sc.x - bladeX, dy = sc.y - bladeY;
                if (dx*dx + dy*dy < bladeR*bladeR)
                    tangentCullSet.insert(cid);
            }
            // Tangent-segment variant (commented out):
            // for (int cid : spatialHash.queryNeighbourhood(bladeX, bladeY)) {
            //     if (originalIds.count(cid) || collidedIds.count(cid)) continue;
            //     const Circle2D& sc = sceneCircles.at(cid);
            //     const float tx = -sc.ny, ty = sc.nx;
            //     const float ax = sc.x - tx*sc.r, ay = sc.y - ty*sc.r;
            //     const float bx = sc.x + tx*sc.r, by = sc.y + ty*sc.r;
            //     const float abx = bx-ax, aby = by-ay, ab2 = abx*abx+aby*aby;
            //     const float t = (ab2 > 0.f)
            //         ? std::clamp((bladeX-ax)*abx/ab2 + (bladeY-ay)*aby/ab2, 0.f, 1.f) : 0.f;
            //     const float ex = ax+t*abx-bladeX, ey = ay+t*aby-bladeY;
            //     if (ex*ex + ey*ey < bladeR*bladeR)
            //         tangentCullSet.insert(cid);
            // }
        }

        // ---------------------------------------------------------------
        // Cutting: delete collided circles, then probe a 16-point stencil
        // on the blade boundary.  A stencil point is kept when it is inside
        // at least one collided circle (min SDF <= 0).  A new scene circle
        // is inserted at each kept point with normal pointing toward the
        // blade centre and radius equal to the blade radius.
        // ---------------------------------------------------------------
        if (doCut) {
            const float bladeX = cursorCircle.x;
            const float bladeY = cursorCircle.y;
            const float bladeR = cursorCircle.r;

            // 1. Delete primary collisions
            for (const Circle2D& c : collidedCircles)
                removeCircle(c.id, sceneCircles, spatialHash, adjacency, idPool);

            // 2. Insert stencil geometry — normals from PRIMARY collisions only
            constexpr int N_STENCIL = 16;  // Let's see if this helps preserve structure
            for (int k = 0; k < N_STENCIL; ++k) {
                const float angle = (glm::two_pi<float>() / N_STENCIL) * static_cast<float>(k);
                const float px = bladeX + bladeR * std::cos(angle);
                const float py = bladeY + bladeR * std::sin(angle);

                bool keepPoint = true;
                for (const Circle2D& c : collidedCircles) {
                    const float ddx = px - c.x, ddy = py - c.y;
                    if (ddx * c.nx + ddy * c.ny > 0.f) { keepPoint = false; break; }
                }
                if (keepPoint) {
                    const float dnx = bladeX - px;
                    const float dny = bladeY - py;
                    const float len = std::sqrt(dnx*dnx + dny*dny);
                    const float nx  = (len > 0.001f) ? dnx / len : 1.f;
                    const float ny  = (len > 0.001f) ? dny / len : 0.f;
                    insertCircle({ -1, px, py, bladeR, nx, ny },
                                 sceneCircles, spatialHash, adjacency, idPool);
                }
            }

            // 3. Secondary deletion: centre filter — non-original circles whose
            //    centre lies inside the blade circle.
            {
                std::vector<int> toDelete;
                for (int cid : spatialHash.queryNeighbourhood(bladeX, bladeY)) {
                    if (originalIds.count(cid)) continue;
                    const Circle2D& sc = sceneCircles.at(cid);
                    const float dx = sc.x - bladeX, dy = sc.y - bladeY;
                    if (dx*dx + dy*dy < bladeR * bladeR)
                        toDelete.push_back(cid);
                }
                for (int cid : toDelete)
                    if (sceneCircles.count(cid))
                        removeCircle(cid, sceneCircles, spatialHash, adjacency, idPool);
            }
            // Tangent-segment variant (commented out):
            // {
            //     std::vector<int> toDelete;
            //     for (int cid : spatialHash.queryNeighbourhood(bladeX, bladeY)) {
            //         if (originalIds.count(cid)) continue;
            //         const Circle2D& sc = sceneCircles.at(cid);
            //         const float tx = -sc.ny, ty = sc.nx;
            //         const float ax = sc.x - tx*sc.r, ay = sc.y - ty*sc.r;
            //         const float bx = sc.x + tx*sc.r, by = sc.y + ty*sc.r;
            //         const float abx = bx-ax, aby = by-ay, ab2 = abx*abx+aby*aby;
            //         const float t = (ab2 > 0.f)
            //             ? std::clamp((bladeX-ax)*abx/ab2+(bladeY-ay)*aby/ab2,0.f,1.f) : 0.f;
            //         const float ex = ax+t*abx-bladeX, ey = ay+t*aby-bladeY;
            //         if (ex*ex + ey*ey < bladeR*bladeR)
            //             toDelete.push_back(cid);
            //     }
            //     for (int cid : toDelete)
            //         if (sceneCircles.count(cid))
            //             removeCircle(cid, sceneCircles, spatialHash, adjacency, idPool);
            // }
        }

        // -- Drawing — use the BACKGROUND draw list so ImGui windows (HUD)
        //    are composited on top of the scene geometry. --
        ImDrawList* dl = ImGui::GetBackgroundDrawList();

        // Background
        dl->AddRectFilled(ImVec2(0.f, 0.f),
                          ImVec2(static_cast<float>(WINDOW_W),
                                 static_cast<float>(WINDOW_H)),
                          COL_BG);

        // Ring-centre crosshair
        const ImU32 crosshair_col = IM_COL32(60, 70, 90, 150);
        dl->AddLine(ImVec2(CX - RING_RADIUS - SCENE_CIRCLE_R, CY),
                    ImVec2(CX + RING_RADIUS + SCENE_CIRCLE_R, CY),
                    crosshair_col, 1.0f);
        dl->AddLine(ImVec2(CX, CY - RING_RADIUS - SCENE_CIRCLE_R),
                    ImVec2(CX, CY + RING_RADIUS + SCENE_CIRCLE_R),
                    crosshair_col, 1.0f);

        // Adjacency edges — draw before circles so they sit underneath
        for (const auto& [id, neighbours] : adjacency) {
            const Circle2D& c = sceneCircles.at(id);
            for (int nb_id : neighbours) {
                if (nb_id < id) continue;   // draw each edge once
                const Circle2D& nb = sceneCircles.at(nb_id);
                dl->AddLine(ImVec2(c.x, c.y), ImVec2(nb.x, nb.y),
                            COL_ADJACENCY_EDGE, 1.0f);
            }
        }

        // Build collided-ID set for draw-time highlight
        std::unordered_map<int,bool> collidedSet;
        for (const Circle2D& c : collidedCircles) collidedSet[c.id] = true;

        // Scene circles: fill/outline first, then overlaid vectors
        for (const auto& [id, c] : sceneCircles) {
            const bool hit     = collidedSet.count(id) > 0;
            const bool tangent = !hit && tangentCullSet.count(id) > 0;
            drawCircle(dl, c.x, c.y, c.r,
                       hit     ? COL_COLLIDED_FILL    :
                       tangent ? COL_TANGENT_FILL     : COL_RING_FILL,
                       hit     ? COL_COLLIDED_OUTLINE :
                       tangent ? COL_TANGENT_OUTLINE  : COL_RING_OUTLINE,
                       COL_RING_CENTER,
                       1.5f, 3.f);
        }
        for (const auto& [id, c] : sceneCircles) {
            drawNormalAndTangent(dl, c, COL_NORMAL, COL_TANGENT);
        }

        // Cursor circle
        drawCircle(dl, cursorCircle.x, cursorCircle.y, cursorCircle.r,
                   COL_CURSOR_FILL, COL_CURSOR_OUTLINE, COL_CURSOR_CENTER,
                   2.0f, 3.f);
        drawNormalAndTangent(dl, cursorCircle, COL_CURSOR_NORMAL, COL_CURSOR_TANGENT);

        // -- HUD overlay --
        ImGui::SetNextWindowPos(ImVec2(8.f, 8.f));
        ImGui::SetNextWindowBgAlpha(0.75f);
        ImGui::Begin("##hud", nullptr,
            ImGuiWindowFlags_NoDecoration |
            ImGuiWindowFlags_NoMove       |
            ImGuiWindowFlags_AlwaysAutoResize);

        ImGui::Text("BubbleCut - Experimental Scene");
        ImGui::Separator();
        ImGui::Text("%.1f FPS", io.Framerate);
        ImGui::Separator();
        ImGui::Text("Scene circles : %d  r=%.0f px",
                    static_cast<int>(sceneCircles.size()), SCENE_CIRCLE_R);
        ImGui::Text("Components : %d",
                    countComponents(adjacency));
        const bool geomHit = !collidedCircles.empty();
        ImGui::Text("Geometric hit : %s", geomHit ? "YES" : "no");
        ImGui::Separator();
        if (ImGui::Button("Reset scene")) resetScene();
        ImGui::SameLine();
        if (cutOnClick) {
            if (ImGui::Button("Mode: Click"))     cutOnClick = false;
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.7f, 0.2f, 0.2f, 1.f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.85f,0.3f, 0.3f, 1.f));
            if (ImGui::Button("Mode: Geometric")) cutOnClick = true;
            ImGui::PopStyleColor(2);
        }
        ImGui::Text("Cursor circle : r=%.0f px", cursorCircle.r);
        ImGui::Text("Mouse pos     : (%.0f, %.0f)", cursorCircle.x, cursorCircle.y);
        ImGui::Text("Cursor normal : (%.2f, %.2f)", cursorCircle.nx, cursorCircle.ny);
        ImGui::Separator();
        ImGui::TextColored(ImVec4(1.f, 0.9f, 0.25f, 1.f),  "-- Normal (yellow)");
        ImGui::TextColored(ImVec4(0.3f, 0.85f, 0.55f, 1.f), "-- Tangent (green)");
        ImGui::TextColored(ImVec4(1.f, 1.f, 1.f, 0.4f),     "-- Adjacency edge (white)");
        ImGui::TextColored(ImVec4(0.86f, 0.24f, 0.86f, 1.f),"-- Cursor collision (magenta)");
        ImGui::TextColored(ImVec4(0.90f, 0.51f, 0.08f, 1.f),"-- Tangent cull (orange)");
        ImGui::Separator();
        ImGui::TextDisabled("ESC - quit");

        ImGui::End();

        // -- Render --
        ImGui::Render();

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        glViewport(0, 0, fbW, fbH);
        // Background clear colour (redundant with the draw-list rect, but
        // prevents any flicker on window resize)
        glClearColor(0.063f, 0.071f, 0.110f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    // -------------------------------------------------------------------------
    // Cleanup
    // -------------------------------------------------------------------------
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
