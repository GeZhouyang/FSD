# First, we need to import the C++ module. It has the same name as this module (plugin_template) but with an underscore
# in front
from hoomd.PSEv3 import _PSEv3
from hoomd.PSEv3 import shear_function

# Next, since we are extending an integration method, we need to bring in the base class and some other parts from
# hoomd
import hoomd
from hoomd.md.methods import Method
from hoomd.filter import ParticleFilter
from hoomd.variant import Variant
from hoomd.data.parameterdicts import ParameterDict

import math

## One step overdamped integration with hydrodynamic interactions

class PSEv3(Method):
    ## Specifies the integrator for Fast Stokesian Dynamics (FSD)
    #
    # filter            Particles on which to apply this method (hoomd-v5: was group)
    # T                 Temperature of the simulation (in energy units)
    # seed              Random seed to use for the run. Simulations that are identical, except for the seed, will follow different trajectories.
    # xi                Ewald splitting parameter
    # error 		Error threshold to use for calculations (Spectral Ewald parameters are determined on the fly using this bound)
    # function_form 	Time dependent shear rate
    # max_strain	Maximum strain of the box
    # fileprefix	Prefix for stresslet output
    # period		Frequency of stresslet output
    # nlist_type	Type of neighbor list to use
    # friction_type	Type of friction to add
    # h0		Maximum distance of frictional contact
    # alpha 		List of frictional magnitudes
    # ndsr              Non-dimensional shear rate (ratio of Stokes drag and max electrostatic repulsion)
    # kappa             inverse Debye length
    # k_n               collision spring constant
    #
    # T can be a variant type, allowing for temperature ramps in simulation runs.
    def __init__(self,
                 filter,
                 T,
                 seed = 0,
                 xi = 0.5,
                 error = 0.001,
                 function_form = None,
                 max_strain = 0.5,
                 fileprefix="stresslet",
                 period = 0,
                 nlist_type = "cell",
                 friction_type = "none",
                 h0 = 0.0,
                 alpha = [ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 ],
                 ndsr = 1e-1, kappa = 1/0.05, k_n = 1e4, beta_AF = 0., epsq = 1e-5, sqm_B1=0., sqm_B2=0.,
                 N_mix=1, coef_B1_mask=1.0, coef_B2_mask=1.0, rot_diff=0., T_ext=0., omega_ext=0.):

        # initialize base class
        super().__init__()

        # filter and T are stored in the parameter dictionary (a scalar T becomes a constant variant)
        param_dict = ParameterDict(filter=ParticleFilter, T=Variant)
        param_dict.update(dict(filter=filter, T=T))
        self._param_dict.update(param_dict)

        # Cutoff distance for real space Ewald Sums
        self.rcut = math.sqrt( - math.log( error ) ) / xi

        # Neighbor list radius: real space Ewald sum, lubrication (4) and pair force (2 + 10/kappa)
        self.rlist = max(self.rcut, 4.0, 2.0 + 10.0/kappa if kappa > 0 else 0.0)

        # Create a neighborlist exclusively for real space interactions. Use cell lists by
        # default, but also allow the user to specify
        if ( nlist_type.upper() == "CELL" ):
            self.nlist_ewald = hoomd.md.nlist.Cell(buffer = 0.4, default_r_cut = self.rlist, exclusions = ())
        elif ( nlist_type.upper() == "TREE" ):
            self.nlist_ewald = hoomd.md.nlist.Tree(buffer = 0.4, default_r_cut = self.rlist, exclusions = ())
        elif ( nlist_type.upper() == "STENCIL" ):
            self.nlist_ewald = hoomd.md.nlist.Stencil(buffer = 0.4, default_r_cut = self.rlist, exclusions = ())
        else:
            raise ValueError("Invalid neighborlist method specified. Valid options are: cell, tree, stencil.")

        # Parameters passed to the c++ class when the method is attached
        self.seed = seed
        self.xi = xi
        self.error = error
        self.function_form = function_form
        self.max_strain = max_strain
        self.fileprefix = fileprefix
        self.period = int( period )
        self.friction_type = friction_type
        self.h0 = h0
        self.alpha = alpha
        self.ndsr = ndsr
        self.kappa = kappa
        self.k_n = k_n
        self.beta_AF = beta_AF
        self.epsq = epsq
        self.sqm_B1 = sqm_B1
        self.sqm_B2 = sqm_B2
        self.N_mix = N_mix
        self.coef_B1_mask = coef_B1_mask
        self.coef_B2_mask = coef_B2_mask
        self.rot_diff = rot_diff
        self.T_ext = T_ext
        self.omega_ext = omega_ext

    def _attach_hook(self):

        sim = self._simulation

        # Initialize the reflected c++ class
        if isinstance(sim.device, hoomd.device.CPU):
            raise RuntimeError("Sorry, we have not written CPU code for Fast Stokesian Dynamics.")

        self.nlist_ewald._attach(sim)

        # Initialize Stokes Class
        self._cpp_obj = _PSEv3.Stokes(sim.state._cpp_sys_def,
                                      sim.state._get_group(self.filter),
                                      self.T,
                                      int(self.seed),
                                      self.nlist_ewald._cpp_obj,
                                      self.xi,
                                      self.error,
                                      self.fileprefix,
                                      self.period,
                                      self.ndsr, self.kappa, self.k_n, self.beta_AF, self.epsq, self.sqm_B1, self.sqm_B2,
                                      int(self.N_mix), self.coef_B1_mask, self.coef_B2_mask, self.rot_diff, self.T_ext, self.omega_ext)

        self._cpp_obj.validateGroup()

        # Set shear conditions if necessary
        if self.function_form is not None:
            self._cpp_obj.setShear(self.function_form.cpp_function, self.max_strain)
        else:
            no_shear_function = shear_function.steady(dt = 0)
            self._cpp_obj.setShear(no_shear_function.cpp_function, self.max_strain)

        # Set up the parameters and resistance functions before running the simulation
        self._cpp_obj.setParams()
        self._cpp_obj.setResistanceTable()
        self._cpp_obj.setFriction(self.friction_type.upper(), self.h0, self.alpha) # must be called AFTER setResistanceTable()
        self._cpp_obj.setSparseMath()
        self._cpp_obj.AllocateWorkSpaces()

        super()._attach_hook()

    ## Changes parameters of an existing integrator
    def set_params(self, T=None, function_form = None, max_strain=0.5):

        if T is not None:
            self.T = T

        if function_form is not None:
            self._cpp_obj.setShear(function_form.cpp_function, max_strain)

    ## Stop any shear
    def stop_shear(self, max_strain = 0.5):
        no_shear_function = shear_function.steady(dt = 0)
        self._cpp_obj.setShear(no_shear_function.cpp_function, max_strain)
