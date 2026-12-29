// Local GND compatibility patch, GPL-2.0. See Ren et al., Fig. 2:
// https://arxiv.org/pdf/1801.01357#page=3 . Include inside the unit-cost
// cut construction, before vertex_cover. The preceding strict cut stays intact.
if (REMOVE_STRATEGY == 3 && cut_edges == 0) {
    std::cerr << "STRICT_PREFIX";
    for (int id : *nodes_id) std::cerr << " " << id;
    std::cerr << std::endl;

#ifndef GND_TRACE_ONLY
    // Only resolve an exact zero between two non-empty sign classes.
    // Leave any other failure to the existing NO_PROGRESS guard.
    bool negative = false, positive = false, zero = false, finite = true;
    for (double v : eigenvector) {
        negative |= v < 0;
        positive |= v > 0;
        zero |= v == 0;
        finite &= std::isfinite(v);
    }
    if (finite && negative && positive && zero) {
        size_t added = 0;
        for (int i = 0; i < gcc_size; ++i) {
            for (int id : *A_new_gcc->at(i)) {
                const int j = id - 1;
                if (i >= j) continue;
                const double x = eigenvector[i], y = eigenvector[j];
                if ((x == 0 && y < 0) || (y == 0 && x < 0)) {
                    A_new_gcc_cover->at(i)->push_back(j + 1);
                    A_new_gcc_cover->at(j)->push_back(i + 1);
                    ++added;
                }
            }
        }
        std::cerr << "GND_ZERO_NONNEGATIVE added_edges=" << added << std::endl;
    }
#endif
}
