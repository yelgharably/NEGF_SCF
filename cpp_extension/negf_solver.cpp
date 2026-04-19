#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <complex>
#include <vector>

// Try to include Eigen with better error handling
#ifdef HAVE_EIGEN
    #include <pybind11/eigen.h>
    #include <Eigen/Dense>
    #include <Eigen/LU>
    #define USE_EIGEN 1
    using Eigen::MatrixXcd;
    using Eigen::VectorXcd;
    using Eigen::VectorXd;
#else
    #define USE_EIGEN 0
#endif

#ifdef _OPENMP
    #include <omp.h>
    #define USE_OPENMP 1
#else
    #define USE_OPENMP 0  
#endif

using namespace std::complex_literals;

// Global constants and utility functions
static constexpr double PI = 3.14159265358979323846;

// Fermi-Dirac distribution
inline double fermi(double E, double mu, double T) {
    if (T <= 0) return (E <= mu) ? 1.0 : 0.0;
    double x = (E - mu) / T;
    if (x > 700) return 0.0;  // avoid overflow
    if (x < -700) return 1.0;
    return 1.0 / (1.0 + std::exp(x));
}

class NEGFSolver {
public:
    
    // Retarded Green's function: G^r = [E*I - H - SigmaL - SigmaR]^{-1}
    static MatrixXcd retarded_green(double E, const MatrixXcd& H, 
                                   const MatrixXcd& SigmaL, const MatrixXcd& SigmaR,
                                   double eta = 1e-6) {
        int N = H.rows();
        MatrixXcd identity = MatrixXcd::Identity(N, N);
        MatrixXcd matrix = (E + 1i*eta) * identity - H - SigmaL - SigmaR;
        return matrix.inverse();
    }
    
    // Lesser Green's function: G^< = G^r * (GammaL*fL + GammaR*fR) * G^{r†}
    static MatrixXcd lesser_green(const MatrixXcd& Gr, const MatrixXcd& GammaL, 
                                 const MatrixXcd& GammaR, double fL, double fR) {
        return Gr * (GammaL * fL + GammaR * fR) * Gr.adjoint();
    }
    
    // Transmission function: T = Tr[GammaL * G^r * GammaR * G^{r†}]
    static double transmission(const MatrixXcd& Gr, const MatrixXcd& GammaL, 
                              const MatrixXcd& GammaR) {
        MatrixXcd temp = GammaL * Gr * GammaR * Gr.adjoint();
        return temp.trace().real();
    }
    
    // Gamma matrix from self-energy: Gamma = i(Sigma - Sigma†)
    static MatrixXcd gamma_from_sigma(const MatrixXcd& Sigma) {
        return 1i * (Sigma - Sigma.adjoint());
    }
    
    // WBL self-energy for semi-infinite leads
    static MatrixXcd self_energy_wbl(double gamma, int N, const std::string& side) {
        MatrixXcd Sigma = MatrixXcd::Zero(N, N);
        std::complex<double> sigma_val = -1i * gamma / 2.0;
        
        if (side == "left") {
            Sigma(0, 0) = sigma_val;
        } else if (side == "right") {
            Sigma(N-1, N-1) = sigma_val;
        }
        
        return Sigma;
    }
    
    // Main energy integration routine (parallelized)
    struct IntegrationResult {
        VectorXd density;
        VectorXd transmission_E;
        double current_estimate;
    };
    
    static IntegrationResult energy_integrals(
        const VectorXd& E_grid, const MatrixXcd& H,
        double muL, double muR, double T_kelvin,
        double gammaL, double gammaR) {
        
        int N = H.rows();
        int nE = E_grid.size();
        
        // Pre-compute self-energies and Gamma matrices
        MatrixXcd SigmaL = self_energy_wbl(gammaL, N, "left");
        MatrixXcd SigmaR = self_energy_wbl(gammaR, N, "right");
        MatrixXcd GammaL = gamma_from_sigma(SigmaL);
        MatrixXcd GammaR = gamma_from_sigma(SigmaR);
        
        // Result arrays
        Eigen::MatrixXd n_i_E = Eigen::MatrixXd::Zero(nE, N);
        VectorXd T_E = VectorXd::Zero(nE);
        
        // Parallel energy loop
        #pragma omp parallel for
        for (int k = 0; k < nE; ++k) {
            double E = E_grid(k);
            
            // Compute Green's functions for this energy
            MatrixXcd Gr = retarded_green(E, H, SigmaL, SigmaR);
            double fL = fermi(E, muL, T_kelvin);
            double fR = fermi(E, muR, T_kelvin);
            MatrixXcd Gless = lesser_green(Gr, GammaL, GammaR, fL, fR);
            
            // Extract diagonal density and transmission
            for (int i = 0; i < N; ++i) {
                n_i_E(k, i) = -Gless(i, i).imag() / PI;
            }
            T_E(k) = transmission(Gr, GammaL, GammaR);
        }
        
        // Integrate density over energy using trapezoidal rule
        VectorXd n_i = VectorXd::Zero(N);
        if (nE > 1) {
            double dE = (E_grid(nE-1) - E_grid(0)) / (nE - 1);
            for (int i = 0; i < N; ++i) {
                n_i(i) = 0.5 * (n_i_E(0, i) + n_i_E(nE-1, i));
                for (int k = 1; k < nE-1; ++k) {
                    n_i(i) += n_i_E(k, i);
                }
                n_i(i) *= dE;
            }
        }
        
        // Estimate current
        double I_est = 0.0;
        if (nE > 1) {
            double dE = (E_grid(nE-1) - E_grid(0)) / (nE - 1);
            I_est = 0.5 * ((fermi(E_grid(0), muL, T_kelvin) - fermi(E_grid(0), muR, T_kelvin)) * T_E(0) +
                          (fermi(E_grid(nE-1), muL, T_kelvin) - fermi(E_grid(nE-1), muR, T_kelvin)) * T_E(nE-1));
            for (int k = 1; k < nE-1; ++k) {
                I_est += (fermi(E_grid(k), muL, T_kelvin) - fermi(E_grid(k), muR, T_kelvin)) * T_E(k);
            }
            I_est *= dE;
        }
        
        return {n_i, T_E, I_est};
    }
};

namespace py = pybind11;

PYBIND11_MODULE(negf_cpp_solver, m) {
    m.doc() = "C++ accelerated NEGF solver for quantum transport";
    
    py::class_<NEGFSolver::IntegrationResult>(m, "IntegrationResult")
        .def_readwrite("density", &NEGFSolver::IntegrationResult::density)
        .def_readwrite("transmission_E", &NEGFSolver::IntegrationResult::transmission_E)
        .def_readwrite("current_estimate", &NEGFSolver::IntegrationResult::current_estimate);
    
    // Direct function exports for hyb.py compatibility
    m.def("retarded_green", &NEGFSolver::retarded_green, "Retarded Green's function");
    m.def("transmission", &NEGFSolver::transmission, "Transmission function");
    m.def("solve_poisson_1d", [](py::array_t<double> rho, py::array_t<double> eps_r, 
                                 double dx, double phi_left, double phi_right) {
        // Simple 1D Poisson solver - can be optimized later
        auto rho_buf = rho.request();
        auto eps_buf = eps_r.request();
        int N = rho_buf.size;
        
        // Convert to Eigen vectors for easier manipulation
        VectorXd rho_vec = Eigen::Map<VectorXd>((double*)rho_buf.ptr, N);
        VectorXd eps_vec = Eigen::Map<VectorXd>((double*)eps_buf.ptr, N);
        
        // Build tridiagonal matrix A and right-hand side b
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(N, N);
        VectorXd b = -rho_vec;
        
        // Boundary conditions
        A(0, 0) = 1.0;
        b(0) = phi_left;
        A(N-1, N-1) = 1.0;
        b(N-1) = phi_right;
        
        // Interior points with finite differences
        for (int i = 1; i < N-1; i++) {
            double eL = eps_vec(i-1);
            double eR = eps_vec(i);
            A(i, i-1) = eL / (dx * dx);
            A(i, i) = -(eL + eR) / (dx * dx);
            A(i, i+1) = eR / (dx * dx);
        }
        
        // Solve linear system
        VectorXd phi = A.ldlt().solve(b);
        
        // Convert back to Python array
        return py::cast(phi);
    }, "1D Poisson solver");
    
    m.def("compute_negf_integrals", [](py::array_t<std::complex<double>> H,
                                      py::array_t<double> E_grid,
                                      double muL, double muR, double T, 
                                      double gammaL, double gammaR,
                                      double kB_eV, double eta) {
        // This is the main energy integration function
        auto H_buf = H.request();
        auto E_buf = E_grid.request();
        
        int N = H_buf.shape[0];  // System size
        int nE = E_buf.size;     // Number of energy points
        
        // Convert input arrays to Eigen matrices
        MatrixXcd H_mat = Eigen::Map<MatrixXcd>((std::complex<double>*)H_buf.ptr, N, N);
        VectorXd E_vec = Eigen::Map<VectorXd>((double*)E_buf.ptr, nE);
        
        // Output arrays
        VectorXd n_i = VectorXd::Zero(N);
        VectorXd T_E = VectorXd::Zero(nE);
        double I_est = 0.0;
        
        // Self-energies (using WBL approximation)
        MatrixXcd SigmaL = MatrixXcd::Zero(N, N);
        MatrixXcd SigmaR = MatrixXcd::Zero(N, N);
        SigmaL(0, 0) = -1i * gammaL / 2.0;
        SigmaR(N-1, N-1) = -1i * gammaR / 2.0;
        
        MatrixXcd GammaL = 1i * (SigmaL - SigmaL.adjoint());
        MatrixXcd GammaR = 1i * (SigmaR - SigmaR.adjoint());
        
        // Energy integration loop (can be parallelized)
        #pragma omp parallel for reduction(+:I_est)
        for (int k = 0; k < nE; k++) {
            double E = E_vec(k);
            
            // Fermi functions
            double fL = fermi(E, muL, T * kB_eV);
            double fR = fermi(E, muR, T * kB_eV);
            
            // Green's function: G^r = [E*I - H - ΣL - ΣR]^{-1}
            MatrixXcd Gr = ((E + 1i*eta) * MatrixXcd::Identity(N, N) - H_mat - SigmaL - SigmaR).inverse();
            
            // Spectral function method for density
            VectorXcd spectral_diag = -Gr.diagonal().imag() / PI;
            VectorXcd gamma_total = GammaL.diagonal() + GammaR.diagonal();
            
            for (int i = 0; i < N; i++) {
                if (std::abs(gamma_total(i)) > 1e-12) {
                    double density_contrib = std::real(spectral_diag(i)) * 
                        (fL * std::real(GammaL(i,i)) + fR * std::real(GammaR(i,i))) / 
                        std::real(gamma_total(i));
                    
                    #pragma omp atomic
                    n_i(i) += density_contrib;
                }
            }
            
            // Transmission: T = Tr[ΓL * G^r * ΓR * G^{r†}]
            T_E(k) = std::real((GammaL * Gr * GammaR * Gr.adjoint()).trace());
            
            // Current estimate
            I_est += (fL - fR) * T_E(k);
        }
        
        // Integrate density (trapezoidal rule)
        double dE = (E_vec(nE-1) - E_vec(0)) / (nE - 1);
        n_i *= dE;
        I_est *= dE;
        
        // Return tuple of results
        return py::make_tuple(py::cast(n_i), py::cast(T_E), I_est);
    }, "High-performance NEGF energy integration");

    // Global functions
    m.def("fermi", &fermi, "Fermi-Dirac distribution");
    
    py::class_<NEGFSolver>(m, "NEGFSolver")
        .def_static("retarded_green", &NEGFSolver::retarded_green, "Retarded Green's function")
        .def_static("lesser_green", &NEGFSolver::lesser_green, "Lesser Green's function")
        .def_static("transmission", &NEGFSolver::transmission, "Transmission function")
        .def_static("gamma_from_sigma", &NEGFSolver::gamma_from_sigma, "Gamma matrix from self-energy")
        .def_static("self_energy_wbl", &NEGFSolver::self_energy_wbl, "WBL self-energy")
        .def_static("energy_integrals", &NEGFSolver::energy_integrals, 
                   "Parallelized energy integration routine");
}