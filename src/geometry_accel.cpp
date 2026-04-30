

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <array>


struct Vec2 { double x, y; };
struct Vec3 { double x, y, z; };
struct Mat3 { double m[3][3]; };


static constexpr double PI = 3.14159265358979323846;
inline double deg2rad(double d) { return d * PI / 180.0; }

static Mat3 mat_mul(const Mat3& A, const Mat3& B) {
    Mat3 C;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0;
            for (int k = 0; k < 3; ++k) s += A.m[i][k] * B.m[k][j];
            C.m[i][j] = s;
        }
    return C;
}

static Mat3 rot_matrix_from_rpy(double roll, double pitch, double yaw) {
    double rx = deg2rad(roll), ry = deg2rad(pitch), rz = deg2rad(yaw);
    double cx = cos(rx), sx = sin(rx);
    double cy = cos(ry), sy = sin(ry);
    double cz = cos(rz), sz = sin(rz);
    Mat3 Rx = {{{1,0,0},{0,cx,-sx},{0,sx,cx}}};
    Mat3 Ry = {{{cy,0,sy},{0,1,0},{-sy,0,cy}}};
    Mat3 Rz = {{{cz,-sz,0},{sz,cz,0},{0,0,1}}};
    return mat_mul(Rz, mat_mul(Ry, Rx));
}

static Vec3 mat_vec(const Mat3& R, const Vec3& v) {
    return {R.m[0][0]*v.x+R.m[0][1]*v.y+R.m[0][2]*v.z,
            R.m[1][0]*v.x+R.m[1][1]*v.y+R.m[1][2]*v.z,
            R.m[2][0]*v.x+R.m[2][1]*v.y+R.m[2][2]*v.z};
}


static double polygon_area(const Vec2* poly, int n) {
    double area = 0;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        area += poly[i].x * poly[j].y - poly[j].x * poly[i].y;
    }
    return 0.5 * area;
}

static void ensure_ccw(Vec2* poly, int n) {
    if (n < 3) return;
    if (polygon_area(poly, n) < 0) {
        for (int i = 0; i < n / 2; ++i)
            std::swap(poly[i], poly[n - 1 - i]);
    }
}

static Vec2 intersect_segment(Vec2 p1, Vec2 p2, Vec2 a, Vec2 b) {
    double denom = (p1.x-p2.x)*(a.y-b.y) - (p1.y-p2.y)*(a.x-b.x);
    if (std::abs(denom) < 1e-9) return p2;
    double t1 = p1.x*p2.y - p1.y*p2.x;
    double t2 = a.x*b.y - a.y*b.x;
    return {(t1*(a.x-b.x) - (p1.x-p2.x)*t2) / denom,
            (t1*(a.y-b.y) - (p1.y-p2.y)*t2) / denom};
}


static int convex_clip(const Vec2* subject, int sn, const Vec2* clipper, int cn,
                       Vec2* out) {

    static thread_local Vec2 buf_a[128], buf_b[128];
    if (sn == 0 || cn == 0) return 0;
    memcpy(buf_a, subject, sn * sizeof(Vec2));
    int on = sn;
    for (int i = 0; i < cn; ++i) {
        Vec2 a = clipper[i], b = clipper[(i+1)%cn];
        Vec2* input = buf_a;
        int in_n = on;
        Vec2* output_buf = buf_b;
        on = 0;
        if (in_n == 0) break;
        double dx = b.x - a.x, dy = b.y - a.y;
        auto inside = [&](const Vec2& p) {
            return dx*(p.y - a.y) - dy*(p.x - a.x) >= 0;
        };
        for (int j = 0; j < in_n; ++j) {
            Vec2 p1 = input[j], p2 = input[(j+1)%in_n];
            bool i1 = inside(p1), i2 = inside(p2);
            if (i1 && i2) {
                output_buf[on++] = p2;
            } else if (i1 && !i2) {
                output_buf[on++] = intersect_segment(p1, p2, a, b);
            } else if (!i1 && i2) {
                output_buf[on++] = intersect_segment(p1, p2, a, b);
                output_buf[on++] = p2;
            }
        }
        memcpy(buf_a, buf_b, on * sizeof(Vec2));
    }
    memcpy(out, buf_a, on * sizeof(Vec2));
    return on;
}


static void make_box_vertices_world(const Vec3& origin, const Vec3& size,
    const Vec3& center, const Vec3& rpy, double out[8][3])
{
    double hx = size.x/2, hy = size.y/2, hz = size.z/2;
    Vec3 locals[8];
    int idx = 0;
    for (double dx : {-hx, hx})
        for (double dy : {-hy, hy})
            for (double dz : {-hz, hz})
                locals[idx++] = {center.x+dx, center.y+dy, center.z+dz};

    Mat3 R = rot_matrix_from_rpy(rpy.x, rpy.y, rpy.z);
    for (int i = 0; i < 8; ++i) {
        Vec3 rv = mat_vec(R, locals[i]);
        out[i][0] = rv.x + origin.x;
        out[i][1] = rv.y + origin.y;
        out[i][2] = rv.z + origin.z;
    }
}


static void footprint_from_verts(const double verts[8][3], Vec2 out[4]) {
    int idx[4] = {0, 2, 6, 4};
    for (int i = 0; i < 4; ++i) {
        out[i].x = verts[idx[i]][0];
        out[i].y = verts[idx[i]][1];
    }
}


static void ego_zone_polygons(const Vec3& origin, const Vec3& rpy,
    const Vec3& size, const Vec3& center,
    Vec2 zones[8][5])
{
    Mat3 R = rot_matrix_from_rpy(rpy.x, rpy.y, rpy.z);
    Vec3 cw = mat_vec(R, center);
    double cwx = origin.x + cw.x, cwy = origin.y + cw.y;
    double sx = size.x, sy = size.y;
    double xe[4] = {-1.5*sx, -0.5*sx, 0.5*sx, 1.5*sx};
    double ye[4] = {-1.5*sy, -0.5*sy, 0.5*sy, 1.5*sy};


    int zix[8] = {0,0,0,1,1,2,2,2};
    int ziy[8] = {0,1,2,0,2,0,1,2};

    for (int z = 0; z < 8; ++z) {
        double x0 = xe[zix[z]], x1 = xe[zix[z]+1];
        double y0 = ye[ziy[z]], y1 = ye[ziy[z]+1];
        Vec3 pts_local[5] = {{x0,y0,0},{x1,y0,0},{x1,y1,0},{x0,y1,0},{x0,y0,0}};
        for (int p = 0; p < 5; ++p) {
            Vec3 rv = mat_vec(R, pts_local[p]);
            zones[z][p] = {rv.x + cwx, rv.y + cwy};
        }
    }
}


static double compute_ttc(
    const Vec3& ego_pos, const Vec3& ego_vel, const Vec3& ego_size,
    const Vec3& ego_rpy,
    const Vec3& npc_pos, const Vec3& npc_vel, const Vec3& npc_size,
    const Vec3& npc_rpy,
    double closing_speed_min)
{
    double dx = npc_pos.x - ego_pos.x, dy = npc_pos.y - ego_pos.y;
    double cd = sqrt(dx*dx + dy*dy);
    if (cd < 1e-6) return 0.0;
    double ux = dx/cd, uy = dy/cd;

    auto proj_half = [&](const Vec3& sz, const Vec3& rpy) {
        Mat3 R = rot_matrix_from_rpy(rpy.x, rpy.y, rpy.z);
        double hx = sz.x/2, hy = sz.y/2;
        return std::abs(R.m[0][0]*ux + R.m[1][0]*uy)*hx +
               std::abs(R.m[0][1]*ux + R.m[1][1]*uy)*hy;
    };

    double ego_half = proj_half(ego_size, ego_rpy);
    double npc_half = proj_half(npc_size, npc_rpy);
    double surface_dist = std::max(0.0, cd - ego_half - npc_half);
    double rvx = npc_vel.x - ego_vel.x, rvy = npc_vel.y - ego_vel.y;
    double closing = -(rvx*ux + rvy*uy);
    if (closing < closing_speed_min) return 1e308;
    return surface_dist / closing;
}


extern "C" {


void batch_process_frames(
    int Td,
    const double* ego_pos, const double* ego_vel, const double* ego_rpy,
    const double* ego_size3, const double* ego_center3,
    const double* est_pos, const double* est_rpy,
    const double* npc_pos_flat,
    const double* npc_vel_flat,
    const double* npc_rpy_flat,
    const double* npc_size_flat,
    const double* npc_center_flat,
    double closing_speed_min,

    double* ego_verts_out,
    double* npc_verts_out,
    double* est_verts_out,
    double* zones_out,
    double* zone_areas_out,
    double* ego_speed_out,
    double* ttc_out
)
{
    Vec3 esz = {ego_size3[0], ego_size3[1], ego_size3[2]};
    Vec3 ecn = {ego_center3[0], ego_center3[1], ego_center3[2]};

    Vec3 nsz[3], ncn[3];
    for (int n = 0; n < 3; ++n) {
        nsz[n] = {npc_size_flat[n*3], npc_size_flat[n*3+1], npc_size_flat[n*3+2]};
        ncn[n] = {npc_center_flat[n*3], npc_center_flat[n*3+1], npc_center_flat[n*3+2]};
    }

    for (int k = 0; k < Td; ++k) {
        Vec3 ep = {ego_pos[k*3], ego_pos[k*3+1], ego_pos[k*3+2]};
        Vec3 ev = {ego_vel[k*3], ego_vel[k*3+1], ego_vel[k*3+2]};
        Vec3 er = {ego_rpy[k*3], ego_rpy[k*3+1], ego_rpy[k*3+2]};


        double ego_v[8][3];
        make_box_vertices_world(ep, esz, ecn, er, ego_v);
        memcpy(ego_verts_out + k*24, ego_v, 24*sizeof(double));


        bool npc_valid[3] = {false, false, false};
        double npc_v[3][8][3];
        for (int n = 0; n < 3; ++n) {
            int off = n * Td * 3 + k * 3;
            if (std::isnan(npc_pos_flat[off])) {

                for (int i = 0; i < 24; ++i)
                    npc_verts_out[n*Td*24 + k*24 + i] = NAN;
            } else {
                npc_valid[n] = true;
                Vec3 np = {npc_pos_flat[off], npc_pos_flat[off+1], npc_pos_flat[off+2]};
                Vec3 nr = {npc_rpy_flat[off], npc_rpy_flat[off+1], npc_rpy_flat[off+2]};
                make_box_vertices_world(np, nsz[n], ncn[n], nr, npc_v[n]);
                memcpy(npc_verts_out + n*Td*24 + k*24, npc_v[n], 24*sizeof(double));
            }
        }


        int est_off = k * 3;
        bool est_valid = !std::isnan(est_pos[est_off]);
        double est_v[8][3];
        if (est_valid) {
            Vec3 estP = {est_pos[est_off], est_pos[est_off+1], est_pos[est_off+2]};
            Vec3 estR = {est_rpy[est_off], est_rpy[est_off+1], est_rpy[est_off+2]};
            make_box_vertices_world(estP, esz, ecn, estR, est_v);
            memcpy(est_verts_out + k*24, est_v, 24*sizeof(double));
        } else {
            for (int i = 0; i < 24; ++i)
                est_verts_out[k*24 + i] = NAN;
        }


        Vec2 zone_pts[8][5];
        ego_zone_polygons(ep, er, esz, ecn, zone_pts);
        for (int z = 0; z < 8; ++z)
            for (int p = 0; p < 5; ++p) {
                zones_out[k*80 + z*10 + p*2]   = zone_pts[z][p].x;
                zones_out[k*80 + z*10 + p*2+1] = zone_pts[z][p].y;
            }


        Vec2 vehicle_fps[4][4];
        int n_vehicles = 0;
        for (int n = 0; n < 3; ++n) {
            if (npc_valid[n]) {
                footprint_from_verts(npc_v[n], vehicle_fps[n_vehicles]);
                ++n_vehicles;
            }
        }
        if (est_valid) {
            footprint_from_verts(est_v, vehicle_fps[n_vehicles]);
            ++n_vehicles;
        }

        for (int z = 0; z < 8; ++z) {
            Vec2 zone_ccw[5];
            memcpy(zone_ccw, zone_pts[z], 5*sizeof(Vec2));
            ensure_ccw(zone_ccw, 5);
            double base = std::abs(polygon_area(zone_ccw, 5));
            double overlap = 0;
            for (int v = 0; v < n_vehicles; ++v) {
                Vec2 vp_ccw[4];
                memcpy(vp_ccw, vehicle_fps[v], 4*sizeof(Vec2));
                ensure_ccw(vp_ccw, 4);
                Vec2 inter[32];
                int in = convex_clip(zone_ccw, 5, vp_ccw, 4, inter);
                if (in >= 3)
                    overlap += std::abs(polygon_area(inter, in));
            }
            zone_areas_out[k*8 + z] = std::max(0.0, base - overlap);
        }


        ego_speed_out[k] = sqrt(ev.x*ev.x + ev.y*ev.y);


        for (int n = 0; n < 3; ++n) {
            int off = n * Td * 3 + k * 3;
            if (!npc_valid[n] || std::isnan(npc_vel_flat[off])) {
                ttc_out[k*3 + n] = 1e308;
            } else {
                Vec3 np = {npc_pos_flat[off], npc_pos_flat[off+1], npc_pos_flat[off+2]};
                Vec3 nv = {npc_vel_flat[off], npc_vel_flat[off+1], npc_vel_flat[off+2]};
                Vec3 nr = {npc_rpy_flat[off], npc_rpy_flat[off+1], npc_rpy_flat[off+2]};
                ttc_out[k*3 + n] = compute_ttc(ep, ev, esz, er, np, nv, nsz[n], nr, closing_speed_min);
            }
        }
    }
}

}
