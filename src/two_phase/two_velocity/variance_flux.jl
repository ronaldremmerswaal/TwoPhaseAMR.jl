# Unresolved tangential variance flux of a partially resolved sliver.
# Opt-in through `FluxMimeticProjection(variance_flux = true)`. The module
# uses only frozen old apertures, old wet lengths and the old PLIC normals,
# so the correction is quadratic in an old velocity with the same skew
# assembly as the viscous layer correction.

@inline function _variance_face_level(mesh, face)
    lm = mesh.blocks[face.minus.block].key.level
    lp = mesh.blocks[face.plus.block].key.level
    return lm == lp ? lm : -1
end

@inline function _variance_clear_face(mesh, geometry, face)
    isnothing(geometry) && return true
    for ref in (face.minus, face.plus)
        _get(geometry.solid.fraction, ref) <= 0 || return false
        _get(geometry.open_fraction, ref) >= 1 || return false
    end
    return true
end

# Next same-axis face across the tangent low (`dir < 0`) or high (`dir > 0`)
# vertex of face `f`. Zero at a domain boundary or missing neighbour.
@inline function _variance_step(mesh, topology, f, dir)
    f > 0 || return 0
    ring = _mimetic_face_ring(topology, f, mesh.faces[f].axis)
    g = dir < 0 ? ring[3] : ring[4]
    return max(g, 0)
end

# Partial phase trace of a mixed incident cell on `face`: whether the trace
# is partial, and whether it touches the local low/high tangent end.
function _variance_phase_trace(field, geometry, face, ref, phase)
    mesh = field.mesh
    lo0, hi0 = _face_local_tangent_interval(mesh, ref, face)
    width = hi0 - lo0
    tol = 256eps(Float64) * max(1.0, abs(lo0), abs(hi0), abs(width))
    frac = _conditional_fraction(field, ref)
    lo, hi = lo0, hi0
    if phase == 1
        lo, hi, _ = _face_liquid_trace(field, geometry, face, ref, frac)
    else
        llo, lhi, _ = _face_liquid_trace(field, geometry, face, ref, frac)
        # The gas part is the complement of the liquid part on the open face.
        if lhi - llo <= tol
            lo, hi = lo0, hi0
        elseif lhi - llo >= width - tol
            lo, hi = lo0, lo0
        elseif llo <= lo0 + tol && lhi <= hi0 + tol
            lo, hi = lhi, hi0
        elseif lhi >= hi0 - tol && llo >= lo0 - tol
            lo, hi = lo0, llo
        else
            return false, false, false
        end
    end
    partial = hi - lo > tol && hi - lo < width - tol
    partial || return false, false, false
    low = lo <= lo0 + tol
    high = hi >= hi0 - tol
    return true, low, high
end

# Vector of unit span along tangent of face `face`, direction `-sgn(n_p·t) t`
# from the outward PLIC normal of phase `phase`; zero on fold/film or when
# the wet segment does not touch exactly the expected end in both cells.
function _variance_wet_end(field, geometry, face, phase)
    mesh = field.mesh
    dir = 0
    tangent = 3 - face.axis
    for ref in (face.minus, face.plus)
        frac = _conditional_fraction(field, ref)
        0 < frac < 1 || return 0
        partial, low, high = _variance_phase_trace(field, geometry, face, ref, phase)
        partial || return 0
        nx = _get(field.normal_x, ref)
        ny = _get(field.normal_y, ref)
        nt = tangent == 1 ? nx : ny
        phase == 2 && (nt = -nt)
        iszero(nt) && return 0
        d = nt > 0 ? -1 : 1
        if d < 0
            low && !high || return 0
        else
            high && !low || return 0
        end
        if iszero(dir)
            dir = d
        elseif dir != d
            return 0
        end
    end
    return dir
end

struct _VarianceAtom
    offset::Int
    slot::Int
    donor::Int
    L::Int
    R::Int
    wphi::Float64
    factor::Float64
end

# Add one synthetic atom of the two-atom cut rule. Its cut slot is `face`,
# donor is `donor`, and `nxt` supplies the exterior slope sample. With
# g = u_d - u_s, r = u_k - u_d, J = u_d - u_o (other phase on the same face),
# ghat = median(0, g, J) is the admissible projection of u_s; beta is the
# sharp slope range of monotone profiles with the three bin means, so
# Phi = h a/(1+a) (beta^2 - 1) ghat^2 is the admissible flux nearest zero.
# Accepted atoms are stored once; the second pass applies the three-column
# limiter and assembles them.
function _variance_add_atom!(
        atoms, wphi_low, wphi_high, mesh, topology, geometry, field, u, A,
        offset, phase, face, donor, nxt, width, weight, dt, rho, level,
    )
    iszero(weight) && return nothing
    a = width
    (0 < a <= 1) || return nothing
    donor > 0 || return nothing
    nxt > 0 || return nothing
    # Each atom uses the spacing of its own refinement level, not a global h.
    h = topology.spacing[topology.face_cells[1, face]]
    fd = mesh.faces[donor]
    _variance_face_level(mesh, fd) == level || return nothing
    _variance_clear_face(mesh, geometry, fd) || return nothing
    A[offset + donor] > 0 || return nothing
    # Direct same-phase neighbours of the donor through its two cells.
    ring = _mimetic_face_ring(topology, donor, fd.axis)
    L, R = ring[1], ring[2]
    L > 0 && R > 0 || return nothing
    fl, fr = mesh.faces[L], mesh.faces[R]
    _variance_face_level(mesh, fl) == level || return nothing
    _variance_face_level(mesh, fr) == level || return nothing
    _variance_clear_face(mesh, geometry, fl) || return nothing
    _variance_clear_face(mesh, geometry, fr) || return nothing
    A[offset + L] > 0 && A[offset + R] > 0 || return nothing
    # The next exterior sample is required; a missing or dry sample is the
    # resolved limit beta = 1, so the atom is skipped.
    fn = mesh.faces[nxt]
    _variance_face_level(mesh, fn) == level || return nothing
    _variance_clear_face(mesh, geometry, fn) || return nothing
    A[offset + nxt] > 0 || return nothing
    unext = u[offset + nxt]
    isfinite(unext) || return nothing
    s = offset + face
    d = offset + donor
    us, ud = u[s], u[d]
    isfinite(us) && isfinite(ud) || return nothing
    g = ud - us
    iszero(g) && return nothing
    r = unext - ud
    # Other phase's velocity on the same geometric face, when it is present.
    nf = length(mesh.faces)
    otheroffset = phase == 1 ? nf : 0
    otheroffset + face <= length(u) || return nothing
    uo = u[otheroffset + face]
    has_other = A[otheroffset + face] > 0 && isfinite(uo)
    ghat = if has_other
        jump_other = ud - uo
        if g * jump_other > 0
            abs(g) <= abs(jump_other) ? g : jump_other
        else
            0.0
        end
    else
        g
    end
    iszero(ghat) && return nothing
    beta = if r * ghat <= 0
        a
    else
        clamp(a + (1 + a) * (r / ghat), a, 1.0)
    end
    Phi = h * (a / (1 + a)) * (beta * beta - 1) * ghat * ghat
    iszero(Phi) && return nothing
    wphi = weight * Phi
    isfinite(wphi) && !iszero(wphi) || return nothing
    factor = dt * rho / (2 * g)
    c = factor * wphi
    isfinite(c) && !iszero(c) || return nothing
    ring = _mimetic_face_ring(topology, face, mesh.faces[face].axis)
    ring[3] == donor && (wphi_low[face] = wphi)
    ring[4] == donor && (wphi_high[face] = wphi)
    push!(atoms, _VarianceAtom(offset, face, donor, L, R, wphi, factor))
    return nothing
end

# Value stored for the ordered slot pair (slot, donor) of a phase; a missing
# or skipped atom counts as zero.
@inline function _variance_pair_flux(
        wphi_low, wphi_high, mesh, topology, slot, donor,
    )
    (slot > 0 && donor > 0) || return 0.0
    ring = _mimetic_face_ring(topology, slot, mesh.faces[slot].axis)
    ring[3] == donor && return wphi_low[slot]
    ring[4] == donor && return wphi_high[slot]
    return 0.0
end

# General, orientation-free unresolved variance-flux correction on the old
# wet support. Symmetric positive/negative face pairs enter only once through
# the dry-end suppression; each accepted cut either is a single atom (full
# donor) or a two-atom partition of the adjacent partial pair. The flux of
# each atom is then limited by the three-column row-pair stencil.
function _variance_flux_momentum(old, u, field, dt)
    mesh = field.mesh
    s = old.s
    topology = s.topology
    geometry = field.geometry
    A = s.apertures
    nf = length(mesh.faces)
    I, J, V = Int[], Int[], Float64[]
    wphi_low = zeros(Float64, nf)
    wphi_high = zeros(Float64, nf)
    for phase in 1:2
        offset = (phase - 1) * nf
        rho = s.density[phase]
        fill!(wphi_low, 0.0)
        fill!(wphi_high, 0.0)
        atoms = _VarianceAtom[]
        for f in 1:nf
            As = A[offset + f]
            0 < As < 1 || continue
            face = mesh.faces[f]
            level = _variance_face_level(mesh, face)
            level >= 0 || continue
            _variance_clear_face(mesh, geometry, face) || continue
            dir = _variance_wet_end(field, geometry, face, phase)
            dir == 0 && continue
            # A partial face across the dry end is the larger member of a
            # two-atom pair; the smaller member assembles the pair.
            dry = _variance_step(mesh, topology, f, -dir)
            if dry > 0
                Adry = A[offset + dry]
                0 < Adry < 1 && continue
            end
            donor = _variance_step(mesh, topology, f, dir)
            donor > 0 || continue
            fd = mesh.faces[donor]
            _variance_face_level(mesh, fd) == level || continue
            _variance_clear_face(mesh, geometry, fd) || continue
            Ad = A[offset + donor]
            Ad > 0 || continue
            tol = 128eps(Float64)
            As <= Ad * (1 + tol) || continue
            a1 = 1 - Ad + As
            a1 > 0 || continue
            w1 = As / a1
            nxt = _variance_step(mesh, topology, donor, dir)
            if Ad < 1 - tol
                # Donor is partial: repartition the adjacent cut pair into
                # widths a1 at s and a2 at d with the same two-atom weights.
                nxt > 0 || continue
                fn = mesh.faces[nxt]
                _variance_face_level(mesh, fn) == level || continue
                _variance_clear_face(mesh, geometry, fn) || continue
                Ak = A[offset + nxt]
                Ak >= 1 - tol || continue  # three adjacent cuts: skip
                a2 = Ad - As
                w2 = (1 - Ad) / a1
                _variance_add_atom!(
                    atoms, wphi_low, wphi_high, mesh, topology, geometry,
                    field, u, A, offset, phase, f, donor, nxt, a1, w1, dt,
                    rho, level,
                )
                if a2 > tol && w2 > 0
                    nxt2 = _variance_step(mesh, topology, nxt, dir)
                    _variance_add_atom!(
                        atoms, wphi_low, wphi_high, mesh, topology,
                        geometry, field, u, A, offset, phase, donor, nxt,
                        nxt2, a2, w2, dt, rho, level,
                    )
                end
            else
                _variance_add_atom!(
                    atoms, wphi_low, wphi_high, mesh, topology, geometry,
                    field, u, A, offset, phase, f, donor, nxt, a1, w1, dt,
                    rho, level,
                )
            end
        end
        # Limiter: each atom compares its weighted flux with the same ordered
        # slot pair in the two neighbouring columns (ring entries 1 and 2 of
        # both the slot and the donor). All fluxes are <= 0, so max keeps the
        # smallest magnitude; a missing pair is zero and skips the atom.
        for atom in atoms
            slot, donor = atom.slot, atom.donor
            rs = _mimetic_face_ring(topology, slot, mesh.faces[slot].axis)
            rd = _mimetic_face_ring(topology, donor, mesh.faces[donor].axis)
            phi_minus = _variance_pair_flux(
                wphi_low, wphi_high, mesh, topology, rs[1], rd[1],
            )
            phi_plus = _variance_pair_flux(
                wphi_low, wphi_high, mesh, topology, rs[2], rd[2],
            )
            phi_lim = max(atom.wphi, phi_minus, phi_plus)
            iszero(phi_lim) && continue
            c = atom.factor * phi_lim
            isfinite(c) && !iszero(c) || continue
            iL, iR = atom.offset + atom.L, atom.offset + atom.R
            id, islot = atom.offset + donor, atom.offset + slot
            # c [(e_L-e_R)(e_d-e_s)' - (e_d-e_s)(e_L-e_R)']
            push!(I, iL, iL, iR, iR, id, islot, id, islot)
            push!(J, id, islot, id, islot, iL, iL, iR, iR)
            push!(V, c, -c, -c, c, -c, c, c, -c)
        end
    end
    isempty(V) && return spzeros(2nf, 2nf)
    return dropzeros!(WetGeometry.assemble_csc!(nothing, I, J, V, 2nf, 2nf))
end
