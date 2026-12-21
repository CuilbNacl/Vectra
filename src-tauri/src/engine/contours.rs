/// Suzuki & Abe (1985) Topological Contour Tracing (`RETR_TREE`, `CHAIN_APPROX_NONE`).
/// Produces exact pixel-chain contours with full outer/hole parent-child hierarchy matching OpenCV.

#[derive(Debug, Clone)]
pub struct ContourNode {
    pub points: Vec<[f64; 2]>,
    pub is_hole: bool,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub depth: usize,
}

// 8-neighborhood clockwise starting from East (0)
// 0: E, 1: SE, 2: S, 3: SW, 4: W, 5: NW, 6: N, 7: NE
const DIRS_CW: [(isize, isize); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

#[inline]
fn dir_index(dr: isize, dc: isize) -> usize {
    match (dr, dc) {
        (0, 1) => 0,
        (1, 1) => 1,
        (1, 0) => 2,
        (1, -1) => 3,
        (0, -1) => 4,
        (-1, -1) => 5,
        (-1, 0) => 6,
        (-1, 1) => 7,
        _ => 0,
    }
}

pub fn find_contours_tree(mask: &[u8], w: usize, h: usize) -> Vec<ContourNode> {
    if w < 3 || h < 3 {
        return Vec::new();
    }

    let mut grid = vec![0i32; w * h];
    for i in 0..w * h {
        if mask[i] > 0 {
            grid[i] = 1;
        }
    }

    let mut contours: Vec<ContourNode> = Vec::new();
    let mut nbd: i32 = 1;

    // Input image from build_working_field always has >= 4px zero padding around all edges.
    // Still enforce bounds safely with 1..h-1 and 1..w-1.
    for r in 1..h - 1 {
        let mut lnbd: i32 = 1;
        for c in 1..w - 1 {
            let val = grid[r * w + c];
            let mut is_outer = false;
            let mut is_hole = false;

            if val == 1 && grid[r * w + (c - 1)] == 0 {
                is_outer = true;
            } else if val >= 1 && grid[r * w + (c + 1)] == 0 {
                is_hole = true;
                if val > 1 {
                    lnbd = val;
                }
            }

            if is_outer || is_hole {
                nbd += 1;
                let border_idx = contours.len();

                // Suzuki-Abe Table 1 parent rule
                let parent = if lnbd <= 1 {
                    None
                } else {
                    let b_prime = (lnbd - 2) as usize;
                    if b_prime < contours.len() {
                        if is_hole == contours[b_prime].is_hole {
                            contours[b_prime].parent
                        } else {
                            Some(b_prime)
                        }
                    } else {
                        None
                    }
                };

                let depth = match parent {
                    Some(p) => contours[p].depth + 1,
                    None => 0,
                };

                // Starting neighbor (i2, j2)
                let (i2_init, j2_init) = if is_outer {
                    (r as isize, (c as isize) - 1)
                } else {
                    (r as isize, (c as isize) + 1)
                };

                let start_cw = dir_index(i2_init - r as isize, j2_init - c as isize);
                let mut found_i1: Option<(isize, isize)> = None;
                for step in 0..8 {
                    let d = (start_cw + step) & 7;
                    let nr = r as isize + DIRS_CW[d].0;
                    let nc = c as isize + DIRS_CW[d].1;
                    if nr >= 0
                        && nr < h as isize
                        && nc >= 0
                        && nc < w as isize
                        && grid[(nr as usize) * w + (nc as usize)] != 0
                    {
                        found_i1 = Some((nr, nc));
                        break;
                    }
                }

                let mut pts: Vec<[f64; 2]> = Vec::new();
                if let Some((i1, j1)) = found_i1 {
                    let mut i2 = i1;
                    let mut j2 = j1;
                    let mut i3 = r as isize;
                    let mut j3 = c as isize;

                    loop {
                        pts.push([j3 as f64, i3 as f64]);

                        // Step 3.3: starting from neighbor counter-clockwise next to (i2, j2),
                        // search counter-clockwise for the first non-zero neighbor (i4, j4).
                        let d_from = dir_index(i2 - i3, j2 - j3);
                        let mut i4 = i3;
                        let mut j4 = j3;
                        let mut east_zero_examined = false;

                        for step in 1..=8 {
                            // CCW step = (d_from - step) mod 8 = (d_from + 8 - step) & 7
                            let d = (d_from + 8 - (step & 7)) & 7;
                            let nr = i3 + DIRS_CW[d].0;
                            let nc = j3 + DIRS_CW[d].1;
                            let nval = if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                                grid[(nr as usize) * w + (nc as usize)]
                            } else {
                                0
                            };
                            if nval != 0 {
                                i4 = nr;
                                j4 = nc;
                                break;
                            } else if d == 0 {
                                east_zero_examined = true;
                            }
                        }

                        // Step 3.4: mark grid[i3, j3]
                        let cur_idx = (i3 as usize) * w + (j3 as usize);
                        if east_zero_examined {
                            grid[cur_idx] = -nbd;
                        } else if grid[cur_idx] == 1 {
                            grid[cur_idx] = nbd;
                        }

                        if i4 == r as isize && j4 == c as isize && i3 == i1 && j3 == j1 {
                            break;
                        }
                        i2 = i3;
                        j2 = j3;
                        i3 = i4;
                        j3 = j4;

                        // Safety cap against malformed loops
                        if pts.len() > w * h * 2 {
                            break;
                        }
                    }
                } else {
                    grid[r * w + c] = -nbd;
                    pts.push([c as f64, r as f64]);
                }

                if let Some(p) = parent {
                    contours[p].children.push(border_idx);
                }

                contours.push(ContourNode {
                    points: pts,
                    is_hole,
                    parent,
                    children: Vec::new(),
                    depth,
                });
            }

            let cur_val = grid[r * w + c];
            if cur_val != 0 && cur_val != 1 {
                lnbd = cur_val.abs();
            }
        }
    }

    contours
}
